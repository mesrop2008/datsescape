"""Main game runner loop with JSONL logging, turn synchronization, and crash resilience."""

from __future__ import annotations

import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import httpx

from .client import ApiError, GameApiClient
from .config import Settings
from .hunt import HuntStrategy
from .models import CommandPlayer, PlayerResponse, RoundInfo
from .strategy import BotStrategy

logger = logging.getLogger("datsescape")


def _safe_filename(name: str) -> str:
    return "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in name)


def _next_poll_delay(remaining: float, arena_ms: float, limit_ms: float) -> float:
    # nextTurnIn is sampled server-side. Discount part of the return trip,
    # never the time spent waiting for our local rate limiter.
    transit = min(0.300, max(0.0, arena_ms - limit_ms) / 2000)
    return max(0.04, min(remaining + 0.025 - transit, 1.55))


def _estimate_turns_left(
    state: PlayerResponse,
    active_round: Optional[RoundInfo],
    server_now: str,
    fetched_at_monotonic: float,
    default_total_turns: int,
) -> int:
    fallback = max(0, default_total_turns - state.turnNo)
    if active_round is None or not active_round.endAt or not server_now or fetched_at_monotonic <= 0:
        return fallback
    try:
        end_dt = datetime.fromisoformat(active_round.endAt.replace("Z", "+00:00"))
        now_dt = datetime.fromisoformat(server_now.replace("Z", "+00:00"))
        elapsed_since_fetch = max(0.0, time.monotonic() - fetched_at_monotonic)
        sec_left = (end_dt - now_dt).total_seconds() - elapsed_since_fetch
        if sec_left <= 0:
            return fallback
        return min(fallback, int(sec_left / 1.5))
    except Exception:
        return fallback


class JsonlRoundLogger:
    """Appends each turn's arena snapshot, sent command, and error events to logs/<roundId>.jsonl."""

    def __init__(self, log_dir: Path) -> None:
        self.log_dir = log_dir
        self.log_dir.mkdir(parents=True, exist_ok=True)

    def write_turn(
        self,
        raw_arena: dict,
        command: CommandPlayer,
        move_status: int,
        move_errors: list[str],
        elapsed_ms: float,
        arena_ms: float = 0.0,
        plan_ms: float = 0.0,
        move_ms: float = 0.0,
        limit_ms: float = 0.0,
    ) -> None:
        round_id = raw_arena.get("roundId", "unknown")
        path = self.log_dir / f"{_safe_filename(str(round_id))}.jsonl"
        record = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "roundId": round_id,
            "turnNo": raw_arena.get("turnNo"),
            "elapsedMs": round(elapsed_ms, 2),
            "arenaMs": round(arena_ms, 2),
            "planMs": round(plan_ms, 2),
            "moveMs": round(move_ms, 2),
            "limitMs": round(limit_ms, 2),
            "moveStatus": move_status,
            "moveErrors": move_errors,
            "arena": raw_arena,
            "command": command.to_payload(),
        }
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    def write_event(self, round_id: str, event: str, detail: str) -> None:
        if not round_id:
            return
        path = self.log_dir / f"{_safe_filename(str(round_id))}.jsonl"
        record = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "roundId": round_id,
            "event": event,
            "detail": detail,
        }
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")


class BotRunner:
    """Continuous game loop syncing with /api/rounds and /api/arena."""

    def __init__(self, settings: Settings, client: Optional[GameApiClient] = None) -> None:
        self.settings = settings
        self.client = client or GameApiClient(
            base_url=settings.base_url,
            token=settings.token,
            max_rps=settings.max_rps,
        )
        self.strategy = (
            BotStrategy(settings.total_turns, settings.center, enable_ring_runner=True)
            if settings.enable_ring_runner
            else HuntStrategy(settings.total_turns, settings.center)
        )
        self.turn_logger = JsonlRoundLogger(settings.log_dir)
        self._last_turn_key: Optional[tuple[str, int]] = None
        self._active_round: Optional[RoundInfo] = None
        self._server_now: str = ""
        self._rounds_fetched_at: float = 0.0
        self._last_rounds_poll: float = 0.0
        self._tracked_round_id: str = ""
        self._prev_coins_by_id: dict[str, int] = {}
        self._est_evac_points: int = 0
        self._evac_count: int = 0
        self._dash_count = 0
        self._vanished_targets = 0
        self._last_targets: dict[str, tuple[str, tuple[int, int]]] = {}
        self._pending_invalid_log_check: bool = False
        self._last_api_logs_fetch_at: float = 0.0
        self._seen_api_log_keys: set[tuple[str, str]] = set()

    def _refresh_rounds_if_needed(self, force: bool = False) -> Optional[RoundInfo]:
        now = time.monotonic()
        if not force and (now - self._last_rounds_poll) < 60.0:
            return self._active_round
        self._last_rounds_poll = now
        try:
            rounds_resp = self.client.get_rounds()
            self._server_now = rounds_resp.now
            self._rounds_fetched_at = time.monotonic()
            for rnd in rounds_resp.rounds:
                if rnd.status.lower() == "active":
                    self._active_round = rnd
                    return rnd
            self._active_round = None
        except Exception as exc:
            logger.warning("Could not fetch /api/rounds: %s", exc)
        return self._active_round

    def _maybe_fetch_invalid_api_logs(self, state: PlayerResponse, arena_received_at: float) -> None:
        """Fetch GET /api/logs only post-move when live mice exist, slack time > 0.65s, and slots are free."""
        if not self._pending_invalid_log_check or not state.mice:
            return
        now = time.monotonic()
        if (now - self._last_api_logs_fetch_at) < 1.5:
            return
        remaining_in_turn = state.nextTurnIn - (now - arena_received_at)
        slot_wait = self.client.limiter.time_until_n_slots_free(1)
        if remaining_in_turn <= 0.65 or slot_wait > 0.0:
            return
        self._pending_invalid_log_check = False
        self._last_api_logs_fetch_at = now
        try:
            api_logs = self.client.get_logs()
        except Exception as exc:
            logger.warning("Could not fetch /api/logs after invalid move: %s", exc)
            return
        new_entries: list[dict[str, str]] = []
        for entry in api_logs:
            key = (entry.time, entry.message)
            if key not in self._seen_api_log_keys:
                self._seen_api_log_keys.add(key)
                new_entries.append({"time": entry.time, "message": entry.message})
        if new_entries:
            for item in new_entries[-10:]:
                logger.warning("API /api/logs [%s]: %s", item["time"], item["message"])
            self.turn_logger.write_event(
                state.roundId,
                "api_logs_invalid",
                json.dumps(new_entries[-20:], ensure_ascii=False),
            )
        if len(self._seen_api_log_keys) > 600:
            self._seen_api_log_keys = set(list(self._seen_api_log_keys)[-300:])

    def _track_combat(self, state: PlayerResponse, cmd: CommandPlayer) -> None:
        # The arena does not return the scoreboard. Count observations only.
        if self._tracked_round_id != state.roundId:
            self._dash_count = self._vanished_targets = 0
        finished = {mv.mouseId for mv in state.moves
                    if mv.action == "dash" and mv.completed and not mv.reason}
        self._dash_count += len(finished)
        if finished and self._last_turn_key == (state.roundId, state.turnNo - 1):
            visible_ids = {e.id for e in state.enemy}
            visible_cells = set(map(tuple, state.cells))
            # Disappearance can also mean the target dashed away. Never
            # credit points locally, and count a coordinated volley once.
            self._vanished_targets += len({
                target for mid, (target, pos) in self._last_targets.items()
                if mid in finished and target not in visible_ids and pos in visible_cells
            })
        self._last_targets = {a.id: (a.target, tuple(a.path[-1])) for a in cmd.mice if a.target and a.path}

    def run_once(self) -> bool:
        """Execute a single turn check + move cycle. Returns True if a move was submitted."""
        try:
            arena_t0 = time.monotonic()
            state, raw_arena = self.client.get_arena()
            arena_received_at = time.monotonic()
            arena_ms = (arena_received_at - arena_t0) * 1000.0
            arena_limit_ms = self.client.last_limit_wait_ms
        except ApiError as exc:
            logger.warning("Arena request returned %s", exc)
            self.turn_logger.write_event(self._tracked_round_id, "arena_api_error", str(exc))
            if exc.status_code == 429:
                time.sleep(0.45)
            elif exc.status_code >= 500:
                time.sleep(0.35)
            else:
                self._refresh_rounds_if_needed(force=False)
                time.sleep(0.8)
            return False
        except (httpx.HTTPError, ValueError) as exc:
            logger.warning("Network/parse error on /api/arena: %s", exc)
            self.turn_logger.write_event(self._tracked_round_id, "arena_net_error", str(exc))
            self.client.reset_connection()
            time.sleep(0.25)
            return False

        turn_key = (state.roundId, state.turnNo)
        if turn_key == self._last_turn_key:
            slot_wait = self.client.limiter.time_until_n_slots_free(2)
            base_wait = (
                max(0.03, min(state.nextTurnIn + 0.025, 0.55))
                if state.nextTurnIn > 0
                else 0.25
            )
            time.sleep(max(base_wait, min(slot_wait, 0.55)))
            return False

        # If turn almost expired on the wire (< 80ms), wait past turn tick without burning a late POST slot.
        if 0.0 < state.nextTurnIn < 0.08:
            slot_wait = self.client.limiter.time_until_n_slots_free(2)
            time.sleep(max(state.nextTurnIn + 0.025, min(slot_wait, 0.55)))
            return False

        if self._last_turn_key is not None and self._last_turn_key[0] != state.roundId:
            logger.info(
                "=== РАУНД %s ЗАВЕРШЁН (лог готов) -> НАЧАЛСЯ НОВЫЙ РАУНД %s ===",
                self._last_turn_key[0],
                state.roundId,
            )
        elif self._last_turn_key is None:
            logger.info("=== СТАРТ РАУНДА %s ===", state.roundId)

        invalid_moves = [mv for mv in state.moves if mv.reason == "invalid"]
        if invalid_moves:
            detail = "; ".join(
                f"mouse={mv.mouseId} action={mv.action} req={mv.requested} steps={mv.steps}"
                for mv in invalid_moves
            )
            logger.warning("Server returned reason='invalid' on turn %s: %s", state.turnNo, detail)
            self.turn_logger.write_event(state.roundId, "invalid_move", detail)
            self._pending_invalid_log_check = True

        t0 = time.monotonic()
        turns_left = _estimate_turns_left(
            state,
            self._active_round,
            self._server_now,
            self._rounds_fetched_at,
            self.settings.total_turns,
        )

        try:
            cmd = self.strategy.decide(state, turns_remaining_hint=turns_left)
        except Exception as exc:
            logger.exception("Strategy error on round %s turn %s: %s", state.roundId, state.turnNo, exc)
            cmd = CommandPlayer(roundId=state.roundId, turnNo=state.turnNo, mice=[])
        plan_ms = (time.monotonic() - t0) * 1000.0

        status = 0
        errors: list[str] = []
        move_ms = 0.0
        move_limit_ms = 0.0
        # A missing command means wait. The server rejects a batch of bare IDs.
        if cmd.recall or any(m.path or m.facing or m.heal for m in cmd.mice):
            move_t0 = time.monotonic()
            try:
                status, pub_err = self.client.send_move(cmd)
                errors = pub_err.errors
                if status >= 400 or errors:
                    logger.warning(
                        "Move response HTTP %s code=%s errors=%s", status, pub_err.code, errors
                    )
            except ApiError as exc:
                status = exc.status_code
                errors = [str(exc)]
                logger.warning("API error sending move on turn %s: %s", state.turnNo, exc)
                if exc.status_code == 429:
                    time.sleep(0.4)
            except Exception as exc:
                errors = [str(exc)]
                logger.warning("Failed sending move on turn %s: %s", state.turnNo, exc)
                self.client.reset_connection()
            move_ms = (time.monotonic() - move_t0) * 1000.0
            move_limit_ms = self.client.last_limit_wait_ms

        limit_ms = arena_limit_ms + move_limit_ms
        elapsed_ms = (time.monotonic() - t0) * 1000.0
        self._track_combat(state, cmd)
        self._last_turn_key = turn_key
        self.turn_logger.write_turn(
            raw_arena,
            cmd,
            status,
            errors,
            elapsed_ms,
            arena_ms=arena_ms,
            plan_ms=plan_ms,
            move_ms=move_ms,
            limit_ms=limit_ms,
        )

        # Avoid non-essential background HTTP calls during respawn wait (len(mice)==0) or near turn boundary.
        if state.mice:
            self._maybe_fetch_invalid_api_logs(state, arena_received_at)
            remaining_in_turn = state.nextTurnIn - (time.monotonic() - arena_received_at)
            if remaining_in_turn > 0.90 and self.client.limiter.time_until_n_slots_free(3) == 0.0:
                self._refresh_rounds_if_needed(force=False)

        coins_carried = sum(m.pocket.coins for m in state.mice)
        if state.roundId != self._tracked_round_id:
            self._tracked_round_id = state.roundId
            self._prev_coins_by_id = {}
            self._est_evac_points = 0
            self._evac_count = 0
        for mouse_id in state.evacuated_ids():
            self._evac_count += 1
            self._est_evac_points += 1 + self._prev_coins_by_id.get(mouse_id, 0) * 15
        self._prev_coins_by_id = {m.id: m.pocket.coins for m in state.mice}

        logger.info(
            "round=%s turn=%d mice=%d enemies=%d coinsHeld=%d evacs=%d evacGross=%d dashesCompleted=%d targetsGone=%d nextTurnIn=%.2fs arena=%.0fms plan=%.0fms move=%.0fms limit=%.0fms calc=%.0fms",
            state.roundId,
            state.turnNo,
            len(state.mice),
            len(state.enemy),
            coins_carried,
            self._evac_count,
            self._est_evac_points,
            self._dash_count,
            self._vanished_targets,
            state.nextTurnIn,
            arena_ms,
            plan_ms,
            move_ms,
            limit_ms,
            elapsed_ms,
        )

        # If server already advanced turn, wait just until 2 rate-limit slots (GET+POST) are free
        # so the next turn does not block inside SlidingWindowRateLimiter and cascade misses.
        err_text = " ".join(errors).lower()
        if "current turn is" in err_text:
            slot_wait = self.client.limiter.time_until_n_slots_free(2)
            if slot_wait > 0.01:
                time.sleep(min(slot_wait, 0.55))
            return True

        # Wake slightly AFTER turn rollover to avoid premature stale GETs that waste rate-limit slots.
        remaining_in_turn = state.nextTurnIn - (time.monotonic() - arena_received_at)
        if state.nextTurnIn > 0.0:
            # A slow handshake may inflate GET time. Bound the compensation
            # using the move round trip on the established connection.
            rtt = arena_ms - arena_limit_ms
            if move_ms > 0:
                rtt = min(rtt, max(240.0, move_ms - move_limit_ms))
            wait_for = _next_poll_delay(remaining_in_turn, rtt, 0.0)
        else:
            wait_for = 0.25
        time.sleep(wait_for)
        return True

    def run_forever(self) -> None:
        logger.info("Starting DatsEscape bot against %s", self.settings.base_url)
        try:
            while True:
                self.run_once()
        except KeyboardInterrupt:
            logger.info("Bot stopped by user.")
        finally:
            self.client.close()
