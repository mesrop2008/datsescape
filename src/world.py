"""Persistent round world state, incremental fog-of-war memory, verified safe cells, traps, teleports, and ball prediction."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Optional

from .models import Coord, LootBag, Mouse, PlayerResponse, to_coord


def opposite_facing(facing: str) -> str:
    return {
        "up": "down",
        "down": "up",
        "left": "right",
        "right": "left",
    }.get(facing, "up")


def dir_vec(facing: str, y_up_sign: int = -1) -> Coord:
    """Return unit step (dx, dy) for a facing direction.

    right is always +X, left is always -X.
    y_up_sign is auto-inferred from initial visibility/moves (-1 for screen coords, +1 for cartesian).
    """
    if facing == "right":
        return (1, 0)
    if facing == "left":
        return (-1, 0)
    if facing == "up":
        return (0, y_up_sign)
    if facing == "down":
        return (0, -y_up_sign)
    return (0, y_up_sign)


def vec_to_facing(dx: int, dy: int, y_up_sign: int = -1) -> Optional[str]:
    if dx == 1 and dy == 0:
        return "right"
    if dx == -1 and dy == 0:
        return "left"
    if dx == 0 and dy == y_up_sign:
        return "up"
    if dx == 0 and dy == -y_up_sign:
        return "down"
    return None


def manhattan(a: Coord, b: Coord) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


@dataclass
class HiddenTrapRecord:
    pos: Coord
    trap_type: str  # "hatch" | "teleport"
    triggered_turn: int
    reactivate_turn: int


@dataclass
class TrackedBall:
    pos: Coord
    facing: str
    last_seen_turn: int
    active: bool = True
    speed: int = 6
    speed_known: bool = False
    alt_pos: Optional[Coord] = None
    alt_facing: Optional[str] = None


_ORTHO_OFFSETS: tuple[Coord, ...] = ((1, 0), (-1, 0), (0, 1), (0, -1))


@dataclass
class WorldMemory:
    """Maintains accumulated squad-wide knowledge for a single roundId."""

    round_id: str = ""
    y_up_sign: int = -1
    y_sign_locked: bool = False
    explicit_center: Optional[Coord] = None
    map_size: Optional[tuple[int, int]] = None
    outer_ring_only_mode: bool = False
    convoy_mode: bool = False
    delivery_mode: bool = False
    confirmed_exits: set[Coord] = field(default_factory=set)

    # Incremental map, verified-safe, dead-end, and frontier sets
    walkable_cells: set[Coord] = field(default_factory=set)
    verified_safe_cells: set[Coord] = field(default_factory=set)
    walls: set[Coord] = field(default_factory=set)
    border_cells: set[Coord] = field(default_factory=set)
    spawn_cells: set[Coord] = field(default_factory=set)
    current_wave_spawn_cells: set[Coord] = field(default_factory=set)
    blocked_spawn_cells: set[Coord] = field(default_factory=set)
    known_cells: set[Coord] = field(default_factory=set)
    dead_ends: set[Coord] = field(default_factory=set)
    raw_frontier_cells: set[Coord] = field(default_factory=set)
    active_frontiers: set[Coord] = field(default_factory=set)
    visited_counts: dict[Coord, int] = field(default_factory=dict)
    visited_cells: set[Coord] = field(default_factory=set)

    # Persistent visible-world loot memory
    coins: dict[Coord, int] = field(default_factory=dict)
    cheese: dict[Coord, int] = field(default_factory=dict)
    bags: dict[Coord, LootBag] = field(default_factory=dict)
    revealed_bags: dict[Coord, LootBag] = field(default_factory=dict)
    piracy_bags: dict[Coord, tuple[LootBag, int]] = field(default_factory=dict)
    ignored_bags: dict[Coord, int] = field(default_factory=dict)
    ignored_bags_by_mouse: dict[tuple[str, Coord], int] = field(default_factory=dict)
    checked_mystery_bags: dict[Coord, int] = field(default_factory=dict)

    # Permanent hatch & teleport memory + directed helpful teleport shortcuts
    known_traps: set[Coord] = field(default_factory=set)
    known_trap_turns: dict[Coord, int] = field(default_factory=dict)
    known_teleports: set[Coord] = field(default_factory=set)
    teleport_links: dict[Coord, Coord] = field(default_factory=dict)  # entry -> exit when advantageous
    teleport_all_links: dict[Coord, Coord] = field(default_factory=dict)  # all entry -> exit pairs
    hidden_traps: dict[Coord, HiddenTrapRecord] = field(default_factory=dict)
    tracked_balls: list[TrackedBall] = field(default_factory=list)
    last_ball_update_turn: int = -1
    ball_hotspots: dict[Coord, int] = field(default_factory=dict)

    # Expedition / wave respawn & mouse tracking
    last_update_turn: int = -1
    last_command_turn: int = -1
    expedition_id: int = 0
    expedition_start_turn: int = 0
    wave_respawned_this_turn: bool = False
    wave_saw_zero_mice: bool = True
    prev_mouse_ids: set[str] = field(default_factory=set)
    prev_mouse_pos: dict[str, Coord] = field(default_factory=dict)
    prev_mouse_hp: dict[str, int] = field(default_factory=dict)
    prev_mouse_speed: dict[str, int] = field(default_factory=dict)
    prev_enemy_threat_mice: set[str] = field(default_factory=set)
    left_spawn_mice: set[str] = field(default_factory=set)
    mouse_spawn_pos: dict[str, Coord] = field(default_factory=dict)
    spawn_anchors: list[Coord] = field(default_factory=list)
    last_command_paths: dict[str, list[Coord]] = field(default_factory=dict)
    collision_streak: dict[str, int] = field(default_factory=dict)
    recent_positions: dict[str, deque[Coord]] = field(default_factory=dict)
    temp_blocked_cells: dict[Coord, int] = field(default_factory=dict)

    # Enemy tracking (AFK / stationary & 1-turn displacement velocity)
    enemy_last_pos: dict[str, Coord] = field(default_factory=dict)
    enemy_last_seen_turn: dict[str, int] = field(default_factory=dict)
    enemy_velocity: dict[str, Coord] = field(default_factory=dict)
    enemy_afk_turns: dict[str, int] = field(default_factory=dict)
    max_seen_immunity: int = 0

    # Current turn snapshots
    visible_now: set[Coord] = field(default_factory=set)
    ball_danger_cells: set[Coord] = field(default_factory=set)
    ball_danger_edges: set[tuple[Coord, Coord]] = field(default_factory=set)
    estimated_center: Optional[Coord] = None
    outer_ring_radius: Optional[float] = None
    _ring_forbidden_sq: float = 0.0
    _ring_refined: bool = False
    _ring_walkable_cache: set[Coord] = field(default_factory=set)
    _ring_walkable_epoch: int = -1
    _ring_walkable_sq: float = -1.0
    _ring_walkable_len: int = -1
    evac_cells: set[Coord] = field(default_factory=set)
    inward_dir: Coord = (0, 0)

    # Incremental map bbox
    _min_x: int = 10**9
    _max_x: int = -(10**9)
    _min_y: int = 10**9
    _max_y: int = -(10**9)

    # Persistent incremental connected-component & frontier cache
    _topology_epoch: int = 0
    _frontier_epoch: int = 0
    _post_update_walkable_len: int = 0
    _broke_walkable_this_turn: bool = False
    _blocked_spawn_shrunk_this_turn: bool = False
    _last_new_walkable: set[Coord] = field(default_factory=set)
    _last_newly_known_count: int = 0
    _comp_cache: dict[bool, list[dict[str, Any]]] = field(default_factory=dict)
    _pending_walkable_by_mode: dict[bool, set[Coord]] = field(default_factory=dict)

    @property
    def other_spawn_cells(self) -> set[Coord]:
        """Backwards-compatible alias for `blocked_spawn_cells`."""
        return self.blocked_spawn_cells

    @property
    def open_frontier_cells(self) -> set[Coord]:
        """Backwards-compatible alias for incremental `active_frontiers`."""
        return self.active_frontiers

    def reset_for_round(self, round_id: str, explicit_center: Optional[Coord] = None) -> None:
        self.round_id = round_id
        self.y_up_sign = -1
        self.y_sign_locked = False
        self.explicit_center = explicit_center
        self.map_size = None
        self.walkable_cells.clear()
        self.verified_safe_cells.clear()
        self.walls.clear()
        self.border_cells.clear()
        self.spawn_cells.clear()
        self.current_wave_spawn_cells.clear()
        self.blocked_spawn_cells.clear()
        self.known_cells.clear()
        self.dead_ends.clear()
        self.raw_frontier_cells.clear()
        self.active_frontiers.clear()
        self.visited_counts.clear()
        self.visited_cells.clear()
        self.coins.clear()
        self.cheese.clear()
        self.bags.clear()
        self.revealed_bags.clear()
        self.piracy_bags.clear()
        self.ignored_bags.clear()
        self.ignored_bags_by_mouse.clear()
        self.checked_mystery_bags.clear()
        self.known_traps.clear()
        self.known_trap_turns.clear()
        self.known_teleports.clear()
        self.teleport_links.clear()
        self.teleport_all_links.clear()
        self.hidden_traps.clear()
        self.tracked_balls.clear()
        self.last_ball_update_turn = -1
        self.ball_hotspots.clear()
        self.last_update_turn = -1
        self.last_command_turn = -1
        self.expedition_id = 0
        self.expedition_start_turn = 0
        self.wave_respawned_this_turn = False
        self.wave_saw_zero_mice = True
        self.prev_mouse_ids.clear()
        self.prev_mouse_pos.clear()
        self.prev_mouse_hp.clear()
        self.prev_mouse_speed.clear()
        self.prev_enemy_threat_mice.clear()
        self.left_spawn_mice.clear()
        self.mouse_spawn_pos.clear()
        self.spawn_anchors.clear()
        self.last_command_paths.clear()
        self.collision_streak.clear()
        self.recent_positions.clear()
        self.temp_blocked_cells.clear()
        self.enemy_last_pos.clear()
        self.enemy_last_seen_turn.clear()
        self.enemy_velocity.clear()
        self.enemy_afk_turns.clear()
        self.max_seen_immunity = 0
        self.visible_now.clear()
        self.ball_danger_cells.clear()
        self.ball_danger_edges.clear()
        self.estimated_center = explicit_center
        self.outer_ring_radius = None
        self._ring_forbidden_sq = 0.0
        self._ring_refined = False
        self._ring_walkable_cache.clear()
        self._ring_walkable_epoch = -1
        self._ring_walkable_sq = -1.0
        self._ring_walkable_len = -1
        self.evac_cells.clear()
        self.confirmed_exits.clear()
        self.inward_dir = (0, 0)
        self._min_x = 10**9
        self._max_x = -(10**9)
        self._min_y = 10**9
        self._max_y = -(10**9)
        self._topology_epoch += 1
        self._frontier_epoch += 1
        self._post_update_walkable_len = 0
        self._broke_walkable_this_turn = False
        self._blocked_spawn_shrunk_this_turn = False
        self._last_new_walkable.clear()
        self._last_newly_known_count = 0
        self._comp_cache.clear()
        self._pending_walkable_by_mode.clear()

    def record_sent_commands(
        self,
        paths_by_mouse: dict[str, list[Coord]],
        turn_no: Optional[int] = None,
    ) -> None:
        self.last_command_paths = {k: list(v) for k, v in paths_by_mouse.items()}
        self.last_command_turn = self.last_update_turn if turn_no is None else turn_no

    def update(self, state: PlayerResponse) -> None:
        self.wave_respawned_this_turn = False
        if state.roundId != self.round_id:
            self.reset_for_round(state.roundId, self.explicit_center)
            self.wave_respawned_this_turn = True

        # Detect external direct mutations to walkable_cells (e.g. test harnesses) before incremental sync.
        if len(self.walkable_cells) != self._post_update_walkable_len:
            self._topology_epoch += 1
            self._frontier_epoch += 1
            self._comp_cache.clear()
            self._pending_walkable_by_mode.clear()

        self._broke_walkable_this_turn = False
        self._blocked_spawn_shrunk_this_turn = False
        self._last_new_walkable = set()
        self._last_newly_known_count = 0

        prev_blocked_sig = (
            len(self.known_traps),
            len(self.known_teleports),
            len(self.blocked_spawn_cells),
            len(self.teleport_links),
            len(self.evac_cells),
        )
        prev_frontier_sig = (
            len(self.active_frontiers),
            len(self.raw_frontier_cells),
            len(self.dead_ends),
            self.estimated_center,
        )

        turn = state.turnNo
        paths_match_prev_turn = self.last_command_turn == (turn - 1)
        newly_blocked_static: set[Coord] = set()
        teleported_this_turn: set[str] = set()
        dashed_this_turn: set[str] = set()
        trap_hit_cells_this_turn: set[Coord] = set()

        # 0. Extract API map hints early so center is available when evaluating teleport shortcuts.
        self._extract_api_map_hints(state)
        self._update_center_estimate()

        # 1. Process last turn's move results -> learn verified_safe_cells, walls, spawns, traps, teleports.
        ball_event_mice = {tev.mouseId for tev in state.trapEvents if tev.type == "ball"}
        cur_hp_by_id = {m.id: m.hp for m in state.mice}
        visible_ball_corridors = [(t.pos, t.facing) for t in state.traps if t.type == "ball"]
        for mv in state.moves:
            if mv.reason == "teleport":
                teleported_this_turn.add(mv.mouseId)
            if mv.action == "dash":
                dashed_this_turn.add(mv.mouseId)

            planned = (
                self.last_command_paths.get(mv.mouseId, [])
                if paths_match_prev_turn and mv.action in ("move", "dash")
                else []
            )
            if planned and mv.steps > 0:
                for step_cell in planned[: mv.steps]:
                    self.visited_counts[step_cell] = self.visited_counts.get(step_cell, 0) + 1
                    self.visited_cells.add(step_cell)

            # Update verified_safe_cells from traversed steps.
            if planned:
                if mv.completed or mv.reason in ("collision", "wall", "border", "spawn"):
                    if mv.steps > 0:
                        for cell in planned[: mv.steps]:
                            self._mark_verified_safe(cell)
                elif mv.reason in ("trap", "teleport"):
                    safe_end = max(0, mv.steps - 1)
                    if safe_end > 0:
                        for cell in planned[:safe_end]:
                            self._mark_verified_safe(cell)

            if mv.reason == "collision":
                if 0 <= mv.steps < len(planned):
                    self.temp_blocked_cells[planned[mv.steps]] = turn + 2
                if mv.steps == 0:
                    self.collision_streak[mv.mouseId] = self.collision_streak.get(mv.mouseId, 0) + 1
                else:
                    self.collision_streak[mv.mouseId] = 0
            else:
                self.collision_streak[mv.mouseId] = 0

            if mv.reason in ("wall", "border", "spawn"):
                if 0 <= mv.steps < len(planned):
                    blocked_cell = planned[mv.steps]
                    self.verified_safe_cells.discard(blocked_cell)
                    if mv.reason == "wall":
                        if blocked_cell not in self.walls:
                            self.walls.add(blocked_cell)
                            newly_blocked_static.add(blocked_cell)
                    elif mv.reason == "border":
                        if blocked_cell not in self.border_cells:
                            self.border_cells.add(blocked_cell)
                            newly_blocked_static.add(blocked_cell)
                    elif mv.reason == "spawn":
                        # Re-entry is forbidden even while the rest of the wave
                        # can still walk OUT through this same doorway.
                        if (mv.mouseId in self.left_spawn_mice and self.spawn_anchors
                                and manhattan(blocked_cell, self.spawn_anchors[-1]) <= 6
                                and blocked_cell in self.visited_cells):
                            self.current_wave_spawn_cells.add(blocked_cell)
                        elif blocked_cell not in self.blocked_spawn_cells:
                            self.blocked_spawn_cells.add(blocked_cell)
                            newly_blocked_static.add(blocked_cell)
                        self._purge_loot_at(blocked_cell)
            elif mv.reason == "trap":
                tpos = self._resolve_step_trigger_cell(mv.mouseId, mv.steps, planned, mv.position)
                if tpos is not None:
                    trap_hit_cells_this_turn.add(tpos)
                    self.verified_safe_cells.discard(tpos)
                    prev_hp = self.prev_mouse_hp.get(mv.mouseId)
                    cur_hp = cur_hp_by_id.get(mv.mouseId)
                    hp_drop = (prev_hp - cur_hp) if (prev_hp is not None and cur_hp is not None) else None
                    is_ball_hit = (
                        mv.mouseId in ball_event_mice
                        or (hp_drop is not None and hp_drop >= 70)
                        or tpos in self.ball_danger_cells
                        or any(self._same_ball_corridor(bp, bf, tpos, bf) for bp, bf in visible_ball_corridors)
                    )
                    if self.delivery_mode and mv.alive and hp_drop != 75 and mv.mouseId not in ball_event_mice:
                        # A surviving ball strike doesn't truncate movement.
                        is_ball_hit = False
                    if is_ball_hit:
                        self.ball_hotspots[tpos] = turn + 10
                    else:
                        self._record_known_trap(tpos, "hatch", turn)
            elif mv.reason == "teleport":
                entry = self._resolve_teleport_entry(mv.mouseId, mv.steps, planned)
                if entry is not None:
                    trap_hit_cells_this_turn.add(entry)
                    self.verified_safe_cells.discard(entry)
                    exit_pos = to_coord(mv.position) if mv.position else None
                    self._record_teleport_outcome(entry, exit_pos, turn)

            if mv.action == "move" and mv.steps > 0 and mv.facing in ("up", "down") and 1 <= mv.steps <= len(planned):
                end_pos = planned[mv.steps - 1]
                prev_pos = (
                    planned[mv.steps - 2]
                    if mv.steps >= 2
                    else self.prev_mouse_pos.get(mv.mouseId)
                )
                if prev_pos is not None:
                    dy = end_pos[1] - prev_pos[1]
                    if dy != 0:
                        self.y_up_sign = dy if mv.facing == "up" else -dy
                        self.y_sign_locked = True

        # 2. Infer y_up_sign from vertical visibility if not yet locked.
        if not self.delivery_mode and not self.y_sign_locked and state.mice:
            self._infer_y_sign(state)

        # 3. Handle empty alive-mice pause turns cleanly.
        if not state.mice:
            self.wave_saw_zero_mice = True
            self.prev_mouse_ids = set()
            self.last_update_turn = turn
            return

        # 4. Wave respawn detection (after 0 alive mice, new UUIDs, OR whole-squad jump > max movement without teleport).
        cur_ids = {m.id for m in state.mice}
        new_ids = cur_ids - self.prev_mouse_ids
        big_non_teleport_jump = False
        silent_teleported: list[tuple[Mouse, Coord]] = []
        if not self.wave_saw_zero_mice and self.prev_mouse_pos:
            shared = [m for m in state.mice if m.id in self.prev_mouse_pos]
            if shared:
                jumped = 0
                for m in shared:
                    prev_p = self.prev_mouse_pos[m.id]
                    if m.id not in teleported_this_turn:
                        if m.id in dashed_this_turn:
                            max_expected = max(m.boosted_dash_range, 14) + 2
                        else:
                            max_expected = max(m.speed, self.prev_mouse_speed.get(m.id, m.speed)) + 6
                        if manhattan(m.pos, prev_p) > max_expected:
                            jumped += 1
                            silent_teleported.append((m, prev_p))
                if jumped == len(shared):
                    big_non_teleport_jump = True
                elif silent_teleported and not (len(cur_ids) > len(self.prev_mouse_ids) or len(new_ids) >= 2):
                    # Individual silent teleport jump without mv.reason == "teleport" -> record trigger entry turn.
                    for m_tp, prev_p in silent_teleported:
                        planned_m = self.last_command_paths.get(m_tp.id, []) if paths_match_prev_turn else []
                        entry_c = planned_m[0] if planned_m else prev_p
                        trap_hit_cells_this_turn.add(entry_c)
                        self._record_teleport_outcome(entry_c, m_tp.pos, turn)

        is_new_wave = (
            self.wave_saw_zero_mice
            or not self.prev_mouse_ids
            or len(cur_ids) > len(self.prev_mouse_ids)
            or len(new_ids) >= 2
            or big_non_teleport_jump
        )
        self.wave_saw_zero_mice = False

        if is_new_wave:
            self.wave_respawned_this_turn = True
            self.expedition_id += 1
            self.expedition_start_turn = turn
            self.left_spawn_mice.clear()
            self.mouse_spawn_pos.clear()
            self.current_wave_spawn_cells.clear()
            self.collision_streak.clear()
            self.recent_positions.clear()
            self.prev_enemy_threat_mice.clear()
            self.last_command_paths.clear()
            xs = [m.pos[0] for m in state.mice]
            ys = [m.pos[1] for m in state.mice]
            if xs and ys:
                self.spawn_anchors.append((sum(xs) // len(xs), sum(ys) // len(ys)))
            for m in state.mice:
                p = m.pos
                self.mouse_spawn_pos[m.id] = p
                if not self.delivery_mode or m.immunityTurns == 0:
                    self.spawn_cells.add(p)
                    self.current_wave_spawn_cells.add(p)
                self.blocked_spawn_cells.discard(p)
        self.prev_mouse_ids = cur_ids

        # 5. Update map geometry and incremental frontier caches in O(|new_cells|).
        cur_cells = {to_coord(c) for c in state.cells}
        cur_cells.update(map(to_coord, state.evacuationCells))
        cur_walls = {to_coord(w) for w in state.walls}
        self.visible_now = cur_cells | cur_walls

        # If a live mouse is standing on a cell now, remove from false spawn blocks and record tunnel/safe status.
        for m in state.mice:
            if m.pos in self.blocked_spawn_cells:
                self.blocked_spawn_cells.discard(m.pos)
                self._blocked_spawn_shrunk_this_turn = True
            # Only while a mouse has not yet left spawn, track cells inside its spawn alcove/tunnel.
            if m.id not in self.left_spawn_mice:
                spawn_o = self.mouse_spawn_pos.get(m.id)
                if m.immunityTurns == 0 and spawn_o is not None and manhattan(m.pos, spawn_o) <= 9:
                    self.current_wave_spawn_cells.add(m.pos)
            if m.pos not in trap_hit_cells_this_turn and m.pos not in self.known_traps and m.pos not in self.known_teleports:
                self._mark_verified_safe(m.pos)

        # Update dynamic spawn immunity ceiling observed so far (e.g. 4 in old rules, 7-8 in patch)
        for m in state.mice:
            if m.immunityTurns > self.max_seen_immunity:
                self.max_seen_immunity = m.immunityTurns
        for e in state.enemy:
            if e.immunityTurns > self.max_seen_immunity:
                self.max_seen_immunity = e.immunityTurns
        enemy_spawn_imm_thresh = max(4, self.max_seen_immunity)

        # Learn verified safe enemy trails. Only pre-ban enemy spawn cells if stationary in alcove
        # or slow-speed (<=5); at speed=8, walked[-4:] is already out on the main outer ring!
        protected_own_cells = self.spawn_cells | self.current_wave_spawn_cells | {m.pos for m in state.mice}
        for e in state.enemy:
            if e.immunityTurns >= enemy_spawn_imm_thresh:
                if not e.walked:
                    ban_pts = [e.pos]
                elif e.speed <= 5:
                    ban_pts = [to_coord(wp) for wp in e.walked[:3]]
                else:
                    ban_pts = []
                for bpos in ban_pts:
                    if bpos not in protected_own_cells:
                        if bpos not in self.blocked_spawn_cells:
                            self.blocked_spawn_cells.add(bpos)
                            newly_blocked_static.add(bpos)
                        self.verified_safe_cells.discard(bpos)
                        self._purge_loot_at(bpos)
            for wp in e.walked:
                self._mark_verified_safe(to_coord(wp))
            self._mark_verified_safe(e.pos)

        if self.delivery_mode:
            # An executed step is also map evidence. In particular, corners
            # behind the mouse may never occur in the current half-plane.
            cur_cells.update(self.verified_safe_cells - self.walkable_cells)
            cur_cells.update(self.known_traps | self.known_teleports)
            cur_cells.update(m.pos for m in state.mice)
            cur_cells.update(b.pos for b in state.bags)
            cur_cells.update(map(to_coord, state.coins))
            cur_cells.update(map(to_coord, state.cheese))
        dead_end_seeds = self._update_geometry_and_frontiers_incremental(
            cur_cells=cur_cells,
            cur_walls=cur_walls,
            extra_static_blocked=newly_blocked_static,
        )

        # Keep verified_safe_cells clean from known hazards & static obstacles.
        self.verified_safe_cells.difference_update(
            self.known_traps | self.known_teleports | self.walls | self.border_cells | self.blocked_spawn_cells
        )

        # Re-evaluate center & evac_cells before collapsing dead_ends so evac_cells are always protected.
        self._update_center_estimate()
        self._reevaluate_teleport_shortcuts(turn)
        if self.evac_cells:
            self.dead_ends.difference_update(self.evac_cells)

        if not self.delivery_mode and (dead_end_seeds or trap_hit_cells_this_turn or newly_blocked_static):
            all_seeds = set(dead_end_seeds)
            for tc in trap_hit_cells_this_turn | newly_blocked_static:
                for dx, dy in _ORTHO_OFFSETS:
                    nb = (tc[0] + dx, tc[1] + dy)
                    if nb in self.walkable_cells:
                        all_seeds.add(nb)
            if self.outer_ring_only_mode and self._ring_forbidden_sq > 0.0:
                all_seeds = {s for s in all_seeds if not self.is_forbidden_labyrinth(s)}
            if all_seeds:
                self._update_dead_ends(all_seeds, mouse_positions=[m.pos for m in state.mice])

        # 6. Mark mice that actually left spawn ONLY after server confirms immunityTurns > 0 or distance > 10.
        for m in state.mice:
            pos = m.pos
            self.visited_counts[pos] = self.visited_counts.get(pos, 0) + 1
            self.visited_cells.add(pos)
            hist = self.recent_positions.setdefault(m.id, deque(maxlen=12))
            hist.append(pos)
            if m.immunityTurns > 0:
                self.left_spawn_mice.add(m.id)
            elif m.id in self.mouse_spawn_pos and manhattan(pos, self.mouse_spawn_pos[m.id]) > 10:
                self.left_spawn_mice.add(m.id)

        # 7. Update trapEvents & detect silent -50 HP hatch hits.
        for tev in state.trapEvents:
            tpos = tev.pos
            if tev.type in ("hatch", "teleport"):
                self.verified_safe_cells.discard(tpos)
                self._record_known_trap(tpos, tev.type, turn)
            elif tev.type == "ball":
                self.ball_hotspots[tpos] = turn + 10

        for m in state.mice:
            prev_hp = self.prev_mouse_hp.get(m.id)
            if (
                prev_hp is not None
                and (prev_hp - m.hp) == 50
                and m.id not in ball_event_mice
                and m.id not in self.prev_enemy_threat_mice
                and m.pos not in self.spawn_cells
                and m.pos not in self.ball_danger_cells
            ):
                self.verified_safe_cells.discard(m.pos)
                self._record_known_trap(m.pos, "hatch", turn)
            elif (
                prev_hp is not None
                and (prev_hp - m.hp) == 75
                and m.id not in self.prev_enemy_threat_mice
            ):
                self.ball_hotspots[m.pos] = turn + 10

        # 8. Track stationary / AFK enemies and 1-turn displacement velocity across turns.
        for e in state.enemy:
            prev_epos = self.enemy_last_pos.get(e.id)
            prev_eturn = self.enemy_last_seen_turn.get(e.id, -999)
            if prev_epos is not None and prev_eturn == turn - 1:
                dx_e = e.pos[0] - prev_epos[0]
                dy_e = e.pos[1] - prev_epos[1]
                if abs(dx_e) + abs(dy_e) <= max(e.boosted_dash_range, e.speed) + 2:
                    self.enemy_velocity[e.id] = (dx_e, dy_e)
                else:
                    self.enemy_velocity.pop(e.id, None)
            else:
                self.enemy_velocity.pop(e.id, None)

            if e.walked:
                self.enemy_afk_turns[e.id] = 0
            elif prev_epos == e.pos:
                self.enemy_afk_turns[e.id] = self.enemy_afk_turns.get(e.id, 0) + 1
            else:
                self.enemy_afk_turns[e.id] = 1
            self.enemy_last_pos[e.id] = e.pos
            self.enemy_last_seen_turn[e.id] = turn

        # 9. Update persistent loot memory for currently visible cells.
        self._update_loot(state)

        # A visible ball proves absence of static traps only along its
        # contiguous known lane. Its current sweep remains dangerous.
        if self.delivery_mode:
            for ball in state.traps:
                if ball.type != "ball":
                    continue
                dx, dy = dir_vec(ball.facing, self.y_up_sign)
                for sign in (-1, 1):
                    p = ball.pos
                    while p in self.walkable_cells:
                        self._mark_verified_safe(p)
                        p = p[0] + sign * dx, p[1] + sign * dy

        # 10. Predict rolling ball trajectories (corridor to wall + >= 2 bounce cells).
        self._predict_balls(state)

        # 11. Save current positions, HPs, speeds, and nearby enemy threats for next turn's inference.
        self.last_update_turn = turn
        self.prev_mouse_pos = {m.id: m.pos for m in state.mice}
        self.prev_mouse_hp = {m.id: m.hp for m in state.mice}
        self.prev_mouse_speed = {m.id: m.speed for m in state.mice}
        self.prev_enemy_threat_mice = {
            m.id
            for m in state.mice
            if any(manhattan(m.pos, e.pos) <= e.boosted_dash_range + 1 for e in state.enemy)
        }

        # 12. Maintain persistent incremental connected-component & frontier epoch state.
        cur_blocked_sig = (
            len(self.known_traps),
            len(self.known_teleports),
            len(self.blocked_spawn_cells),
            len(self.teleport_links),
            len(self.evac_cells),
        )
        topo_bumped = False
        if (
            self.wave_respawned_this_turn
            or self._broke_walkable_this_turn
            or self._blocked_spawn_shrunk_this_turn
            or cur_blocked_sig != prev_blocked_sig
        ):
            self._topology_epoch += 1
            self._comp_cache.clear()
            self._pending_walkable_by_mode.clear()
            topo_bumped = True
        elif self._last_new_walkable:
            self._pending_walkable_by_mode.setdefault(False, set()).update(self._last_new_walkable)
            self._pending_walkable_by_mode.setdefault(True, set()).update(self._last_new_walkable)

        cur_frontier_sig = (
            len(self.active_frontiers),
            len(self.raw_frontier_cells),
            len(self.dead_ends),
            self.estimated_center,
        )
        if (
            topo_bumped
            or cur_frontier_sig != prev_frontier_sig
            or self._last_newly_known_count > 0
            or newly_blocked_static
            or trap_hit_cells_this_turn
        ):
            self._frontier_epoch += 1

        self._post_update_walkable_len = len(self.walkable_cells)

    def _mark_verified_safe(self, pos: Coord) -> None:
        if (
            pos not in self.known_traps
            and pos not in self.known_teleports
            and pos not in self.teleport_links
            and pos not in self.walls
            and pos not in self.border_cells
            and pos not in self.blocked_spawn_cells
        ):
            self.verified_safe_cells.add(pos)

    def _resolve_step_trigger_cell(
        self,
        mouse_id: str,
        steps: int,
        planned: list[Coord],
        mv_pos: list[int],
    ) -> Optional[Coord]:
        if planned and steps > 0 and steps <= len(planned):
            return planned[steps - 1]
        if steps == 0:
            prev = self.prev_mouse_pos.get(mouse_id)
            if prev is not None:
                return prev
            if mv_pos:
                return to_coord(mv_pos)
            if planned:
                return planned[0]
        if mv_pos:
            return to_coord(mv_pos)
        return self.prev_mouse_pos.get(mouse_id)

    def _resolve_teleport_entry(
        self,
        mouse_id: str,
        steps: int,
        planned: list[Coord],
    ) -> Optional[Coord]:
        if planned and 1 <= steps <= len(planned):
            return planned[steps - 1]
        return self.prev_mouse_pos.get(mouse_id) or (planned[0] if planned else None)

    def _record_teleport_outcome(
        self, entry: Coord, exit_pos: Optional[Coord], turn: int
    ) -> None:
        if exit_pos is not None:
            self.teleport_all_links[entry] = exit_pos
        if self.outer_ring_only_mode or self.delivery_mode:
            # In Wolfpack mode, teleports risk throwing mice off-pack or into inner labyrinth; block entry unless strictly on ring shortcut
            self.teleport_links.pop(entry, None)
            self._record_known_trap(entry, "teleport", turn)
            return
        self.known_trap_turns[entry] = turn
        center = self.estimated_center
        if (
            exit_pos is not None
            and center is not None
            and manhattan(exit_pos, center) < manhattan(entry, center) - 15
        ):
            self.teleport_links[entry] = exit_pos
            self.known_teleports.discard(entry)
            self.hidden_traps.pop(entry, None)
        else:
            self.teleport_links.pop(entry, None)
            self._record_known_trap(entry, "teleport", turn)

    def _reevaluate_teleport_shortcuts(self, turn: int) -> None:
        if self.outer_ring_only_mode or self.delivery_mode:
            return
        center = self.estimated_center
        if center is None or not self.teleport_all_links:
            return
        for entry, exit_pos in self.teleport_all_links.items():
            if manhattan(exit_pos, center) < manhattan(entry, center) - 15:
                self.teleport_links[entry] = exit_pos
                self.known_teleports.discard(entry)
                self.hidden_traps.pop(entry, None)
            else:
                self.teleport_links.pop(entry, None)
                if entry not in self.known_teleports or entry not in self.hidden_traps:
                    orig_turn = self.known_trap_turns.get(entry, turn)
                    self._record_known_trap(entry, "teleport", orig_turn)

    def _record_known_trap(self, pos: Coord, trap_type: str, turn: int) -> None:
        if trap_type == "teleport":
            self.known_teleports.add(pos)
        else:
            self.known_traps.add(pos)
        self.known_trap_turns[pos] = turn
        self.verified_safe_cells.discard(pos)
        self.hidden_traps[pos] = HiddenTrapRecord(
            pos=pos,
            trap_type=trap_type,
            triggered_turn=turn,
            reactivate_turn=turn + 5,
        )
        self.raw_frontier_cells.discard(pos)
        self.active_frontiers.discard(pos)

    @property
    def exit_point(self) -> Coord:
        if self.map_size is not None:
            return (self.map_size[0] // 2, self.map_size[1] // 2)
        if self.estimated_center is not None:
            return self.estimated_center
        return (411, 411)

    def is_trap_on_cooldown(self, pos: Coord, turn_no: int) -> bool:
        trig = self.known_trap_turns.get(pos)
        if trig is None:
            rec = self.hidden_traps.get(pos)
            trig = rec.triggered_turn if rec is not None else None
        if trig is None:
            return False
        return turn_no <= trig + 4

    def is_trap_active(self, pos: Coord, turn_no: int) -> bool:
        if pos in self.teleport_links:
            return False
        if pos not in self.known_traps and pos not in self.known_teleports and pos not in self.known_trap_turns:
            return False
        trig = self.known_trap_turns.get(pos)
        if trig is None:
            return True
        return turn_no >= trig + 5

    def active_trap_penalties(self, turn_no: int, penalty: float = 60.0) -> dict[Coord, float]:
        out: dict[Coord, float] = {}
        for pos in self.known_traps | self.known_teleports | set(self.known_trap_turns):
            if pos in self.teleport_links:
                continue
            if self.is_trap_active(pos, turn_no):
                out[pos] = penalty
        return out

    def _purge_loot_at(self, pos: Coord) -> None:
        self.coins.pop(pos, None)
        self.cheese.pop(pos, None)
        self.bags.pop(pos, None)

    def _update_geometry_and_frontiers_incremental(
        self,
        cur_cells: set[Coord],
        cur_walls: set[Coord],
        extra_static_blocked: set[Coord],
    ) -> set[Coord]:
        static_walls = self.walls | self.border_cells | self.blocked_spawn_cells
        new_walls = cur_walls - self.walls
        if new_walls:
            self.walls.update(new_walls)
            static_walls |= new_walls

        all_new_static = new_walls | extra_static_blocked
        new_walkable = cur_cells - self.walkable_cells - static_walls

        if all_new_static:
            if any(c in self.walkable_cells for c in all_new_static):
                self._broke_walkable_this_turn = True
            self.walkable_cells.difference_update(all_new_static)
            self.verified_safe_cells.difference_update(all_new_static)
            self.dead_ends.difference_update(all_new_static)
            self.raw_frontier_cells.difference_update(all_new_static)
            self.active_frontiers.difference_update(all_new_static)

        if new_walkable:
            self.walkable_cells.update(new_walkable)
            self._last_new_walkable.update(new_walkable)

        newly_known = new_walkable | all_new_static
        self._last_newly_known_count = len(newly_known)
        if not newly_known:
            return set()

        self.known_cells.update(newly_known)

        for x, y in newly_known:
            if x < self._min_x:
                self._min_x = x
            if x > self._max_x:
                self._max_x = x
            if y < self._min_y:
                self._min_y = y
            if y > self._max_y:
                self._max_y = y

        if self.delivery_mode:
            # The delivery planner checks frontier neighbours on its own BFS.
            return set()
        walkable = self.walkable_cells
        known = self.known_cells
        raw_check: set[Coord] = set(new_walkable)
        dead_end_seeds: set[Coord] = set()
        for x, y in newly_known:
            for dx, dy in _ORTHO_OFFSETS:
                nb = (x + dx, y + dy)
                if nb in walkable:
                    raw_check.add(nb)
                    if (x, y) in all_new_static:
                        dead_end_seeds.add(nb)

        changed_raw: set[Coord] = set()
        for p in raw_check:
            if (
                p not in walkable
                or p in self.dead_ends
                or p in self.known_traps
                or p in self.known_teleports
            ):
                if p in self.raw_frontier_cells:
                    self.raw_frontier_cells.discard(p)
                if p in self.active_frontiers:
                    self.active_frontiers.discard(p)
                    dead_end_seeds.add(p)
                continue
            px, py = p
            has_unknown = (
                (px + 1, py) not in known
                or (px - 1, py) not in known
                or (px, py + 1) not in known
                or (px, py - 1) not in known
            )
            if has_unknown:
                if p not in self.raw_frontier_cells:
                    self.raw_frontier_cells.add(p)
                    changed_raw.add(p)
            else:
                if p in self.raw_frontier_cells:
                    self.raw_frontier_cells.discard(p)
                if p in self.active_frontiers:
                    self.active_frontiers.discard(p)
                dead_end_seeds.add(p)

        if len(newly_known) > 80:
            prev_active = self.active_frontiers
            new_active = {
                p
                for p in self.raw_frontier_cells
                if p not in self.dead_ends and self.has_open_unknown_neighbor(p)
            }
            dead_end_seeds |= (prev_active - new_active)
            dead_end_seeds |= {p for p in new_walkable if p not in new_active}
            self.active_frontiers = new_active
            return dead_end_seeds

        shadow_recheck: set[Coord] = set(changed_raw)
        raw = self.raw_frontier_cells
        for cx, cy in newly_known:
            for k in range(-12, 13):
                for off in (-1, 0, 1):
                    c1 = (cx + k, cy + off)
                    if c1 in raw:
                        shadow_recheck.add(c1)
                    c2 = (cx + off, cy + k)
                    if c2 in raw:
                        shadow_recheck.add(c2)

        for p in shadow_recheck:
            if p not in self.dead_ends and self.has_open_unknown_neighbor(p):
                self.active_frontiers.add(p)
            else:
                if p in self.active_frontiers:
                    self.active_frontiers.discard(p)
                dead_end_seeds.add(p)

        for p in new_walkable:
            if p not in self.active_frontiers:
                dead_end_seeds.add(p)

        return dead_end_seeds

    def _update_dead_ends(
        self, seed_cells: set[Coord], mouse_positions: Optional[list[Coord]] = None
    ) -> None:
        """Cascade-collapse 1-wide and 2-wide closed dead-ends and enclosed looped pockets."""
        walkable = self.walkable_cells
        dead = self.dead_ends
        traps = self.known_traps
        tps = self.known_teleports
        active = self.active_frontiers
        evac = self.evac_cells
        tp_links = self.teleport_links

        def is_live(c: Coord) -> bool:
            return c in walkable and c not in dead and c not in traps and c not in tps

        def is_protected(c: Coord) -> bool:
            return c in active or c in evac or c in tp_links

        # Pass 1: fast cascading fold for degree<=1 cells and flat 2-cell corridor end caps.
        q: deque[Coord] = deque(c for c in seed_cells if is_live(c) and not is_protected(c))
        queued = set(q)
        collapsed_tips: set[Coord] = set()

        while q:
            u = q.popleft()
            queued.discard(u)
            if not is_live(u) or is_protected(u):
                continue
            ux, uy = u
            nbs_u = [
                (ux + dx, uy + dy)
                for dx, dy in _ORTHO_OFFSETS
                if is_live((ux + dx, uy + dy))
            ]

            if len(nbs_u) <= 1:
                dead.add(u)
                self.raw_frontier_cells.discard(u)
                active.discard(u)
                collapsed_tips.add(u)
                for nb in nbs_u:
                    if nb not in queued and not is_protected(nb):
                        q.append(nb)
                        queued.add(nb)
                continue

            if len(nbs_u) == 2:
                folded_pair = False
                for v in nbs_u:
                    if is_protected(v):
                        continue
                    vx, vy = v
                    nbs_v = [
                        (vx + dx, vy + dy)
                        for dx, dy in _ORTHO_OFFSETS
                        if is_live((vx + dx, vy + dy))
                    ]
                    exits = (set(nbs_u) | set(nbs_v)) - {u, v}
                    if not exits:
                        folded_pair = True
                    elif len(exits) <= 2:
                        if uy == vy:
                            # Horizontal cap pair {u, v}: all exits strictly above or all strictly below.
                            folded_pair = all(ex in (ux, vx) and ey == uy + 1 for ex, ey in exits) or all(
                                ex in (ux, vx) and ey == uy - 1 for ex, ey in exits
                            )
                        elif ux == vx:
                            # Vertical cap pair {u, v}: all exits strictly right or all strictly left.
                            folded_pair = all(ey in (uy, vy) and ex == ux + 1 for ex, ey in exits) or all(
                                ey in (uy, vy) and ex == ux - 1 for ex, ey in exits
                            )
                    if folded_pair:
                        dead.add(u)
                        dead.add(v)
                        self.raw_frontier_cells.discard(u)
                        self.raw_frontier_cells.discard(v)
                        active.discard(u)
                        active.discard(v)
                        collapsed_tips.add(u)
                        collapsed_tips.add(v)
                        for nb in exits:
                            if nb not in queued and not is_protected(nb):
                                q.append(nb)
                                queued.add(nb)
                        break

        # Pass 2: Choke-cut enclosed-pocket detector (handles 2-wide loops and closed multi-pillar rooms).
        if not active and not (evac & walkable):
            return

        targets_set = active | (evac & walkable) | set(tp_links)
        pocket_seeds: list[Coord] = []
        seen_seed: set[Coord] = set()
        if mouse_positions:
            for mp in mouse_positions:
                if is_live(mp) and not is_protected(mp) and mp not in seen_seed:
                    pocket_seeds.append(mp)
                    seen_seed.add(mp)
        for src_set in (collapsed_tips, seed_cells):
            for c in src_set:
                if len(pocket_seeds) >= 12:
                    break
                if is_live(c) and not is_protected(c) and c not in seen_seed:
                    pocket_seeds.append(c)
                    seen_seed.add(c)
                elif c in dead:
                    cx, cy = c
                    for dx, dy in _ORTHO_OFFSETS:
                        nb = (cx + dx, cy + dy)
                        if is_live(nb) and not is_protected(nb) and nb not in seen_seed:
                            pocket_seeds.append(nb)
                            seen_seed.add(nb)

        checked_regions: set[Coord] = set()
        for seed in pocket_seeds[:8]:
            if seed in checked_regions or not is_live(seed) or is_protected(seed):
                continue

            # 1) Shortest BFS path from seed to nearest active frontier / evac cell (max 280 nodes).
            q_path: deque[Coord] = deque([seed])
            parent: dict[Coord, Coord] = {}
            seen_p: set[Coord] = {seed}
            found_target: Optional[Coord] = None
            while q_path and len(seen_p) < 280:
                cur = q_path.popleft()
                if cur in targets_set:
                    found_target = cur
                    break
                cx, cy = cur
                for dx, dy in _ORTHO_OFFSETS:
                    nb = (cx + dx, cy + dy)
                    if nb not in seen_p and is_live(nb):
                        seen_p.add(nb)
                        parent[nb] = cur
                        q_path.append(nb)

            if found_target is None:
                # Enclosed sealed component with 0 frontiers (<= 220 cells and minority of map)
                if not q_path and 2 <= len(seen_p) <= 220 and len(seen_p) < max(10, len(walkable) // 2):
                    dead.update(seen_p)
                    self.raw_frontier_cells.difference_update(seen_p)
                checked_regions.update(seen_p)
                continue

            path_to_exit: list[Coord] = []
            cur = found_target
            while cur != seed:
                path_to_exit.append(cur)
                cur = parent[cur]
            path_to_exit.append(seed)
            path_to_exit.reverse()

            # 2) Identify 1-wide / 2-wide wall-bounded chokes along path_to_exit (from frontier side toward seed).
            candidate_cuts: list[tuple[Coord, ...]] = []
            for p_cell in reversed(path_to_exit[:-1]):
                if p_cell == seed:
                    continue
                px, py = p_cell
                # Check horizontal choke (blocked left & right)
                if not is_live((px - 1, py)) and not is_live((px + 1, py)):
                    candidate_cuts.append((p_cell,))
                # Check vertical choke (blocked up & down)
                elif not is_live((px, py - 1)) and not is_live((px, py + 1)):
                    candidate_cuts.append((p_cell,))
                # Check 2-wide horizontal doorway {p_cell, p_cell+(1,0)} or {p_cell-(1,0), p_cell}
                if is_live((px + 1, py)) and not is_live((px - 1, py)) and not is_live((px + 2, py)):
                    candidate_cuts.append((p_cell, (px + 1, py)))
                elif is_live((px - 1, py)) and not is_live((px - 2, py)) and not is_live((px + 1, py)):
                    candidate_cuts.append(((px - 1, py), p_cell))
                # Check 2-wide vertical doorway
                if is_live((px, py + 1)) and not is_live((px, py - 1)) and not is_live((px, py + 2)):
                    candidate_cuts.append((p_cell, (px, py + 1)))
                elif is_live((px, py - 1)) and not is_live((px, py - 2)) and not is_live((px, py + 1)):
                    candidate_cuts.append(((px, py - 1), p_cell))

            # Deduplicate ordered choke cuts and test up to 4 closest to the exit!
            tested_cuts: set[tuple[Coord, ...]] = set()
            collapsed_pocket = False
            for cut in candidate_cuts:
                norm_cut = tuple(sorted(cut))
                if norm_cut in tested_cuts or seed in cut:
                    continue
                tested_cuts.add(norm_cut)
                if len(tested_cuts) > 4:
                    break

                cut_set = set(cut)
                q_cut: deque[Coord] = deque([seed])
                pocket_vis: set[Coord] = {seed}
                aborted = False
                while q_cut:
                    cur = q_cut.popleft()
                    cx, cy = cur
                    for dx, dy in _ORTHO_OFFSETS:
                        nb = (cx + dx, cy + dy)
                        if nb in pocket_vis or nb in cut_set or not is_live(nb):
                            continue
                        if is_protected(nb):
                            aborted = True
                            break
                        pocket_vis.add(nb)
                        if len(pocket_vis) > 280:
                            aborted = True
                            break
                        q_cut.append(nb)
                    if aborted:
                        break

                if not aborted and len(pocket_vis) >= 1:
                    dead.update(pocket_vis)
                    self.raw_frontier_cells.difference_update(pocket_vis)
                    active.difference_update(pocket_vis)
                    checked_regions.update(pocket_vis)
                    collapsed_pocket = True
                    break

            if not collapsed_pocket:
                checked_regions.add(seed)

    def _infer_y_sign(self, state: PlayerResponse) -> None:
        neg_votes = 0
        pos_votes = 0
        all_pts = [to_coord(c) for c in state.cells] + [to_coord(w) for w in state.walls]
        if not all_pts:
            return
        for m in state.mice:
            if m.facing not in ("up", "down"):
                continue
            mx, my = m.pos
            above = sum(1 for _, y in all_pts if y < my)
            below = sum(1 for _, y in all_pts if y > my)
            if m.facing == "up":
                if above > below * 2 and above >= 5:
                    neg_votes += 1
                elif below > above * 2 and below >= 5:
                    pos_votes += 1
            else:
                if below > above * 2 and below >= 5:
                    neg_votes += 1
                elif above > below * 2 and above >= 5:
                    pos_votes += 1
        if neg_votes > pos_votes:
            self.y_up_sign = -1
            self.y_sign_locked = True
        elif pos_votes > neg_votes:
            self.y_up_sign = 1
            self.y_sign_locked = True

    def _update_loot(self, state: PlayerResponse) -> None:
        vis = self.visible_now | {m.pos for m in state.mice}
        for pos in vis:
            self._purge_loot_at(pos)

        turn = state.turnNo
        blocked_static = self.blocked_spawn_cells
        for entry in state.coins:
            if len(entry) >= 2:
                pos = (int(entry[0]), int(entry[1]))
                if pos not in blocked_static:
                    self.coins[pos] = self.coins.get(pos, 0) + 1
        for entry in state.cheese:
            if len(entry) >= 2:
                pos = (int(entry[0]), int(entry[1]))
                if pos not in blocked_static:
                    self.cheese[pos] = self.cheese.get(pos, 0) + 1

        cur_bag_positions: set[Coord] = set()
        mice_by_pos: dict[Coord, list[str]] = {}
        for m in state.mice:
            mice_by_pos.setdefault(m.pos, []).append(m.id)

        for bag in state.bags:
            if bag.pos not in blocked_static:
                cur_bag_positions.add(bag.pos)
                standing_mice = mice_by_pos.get(bag.pos)
                is_mystery = (
                    bag.coins == 0
                    and bag.cheese == 0
                    and bag.armor == 0
                    and bag.belt == 0
                    and bag.boots == 0
                    and bag.cap == 0
                )
                if standing_mice:
                    if is_mystery:
                        self.revealed_bags.pop(bag.pos, None)
                        self.piracy_bags.pop(bag.pos, None)
                    else:
                        self.revealed_bags[bag.pos] = bag
                        if bag.coins == 0 and bag.pos in self.piracy_bags:
                            self.piracy_bags.pop(bag.pos, None)
                    self.bags[bag.pos] = bag
                    for mid in standing_mice:
                        self.ignored_bags_by_mouse[(mid, bag.pos)] = turn + 20
                    self.checked_mystery_bags[bag.pos] = turn + 20
                    if bag.boots == 0 and bag.armor == 0 and bag.cheese == 0 and bag.cap == 0 and bag.belt == 0:
                        self.ignored_bags[bag.pos] = turn + 20
                elif is_mystery and (bag.pos in self.revealed_bags or bag.pos in self.piracy_bags):
                    # Preserve revealed/piracy contents until inspected on the cell.
                    cached_bag = self.revealed_bags.get(bag.pos) or self.piracy_bags[bag.pos][0]
                    self.revealed_bags[bag.pos] = cached_bag
                    self.bags[bag.pos] = cached_bag
                else:
                    self.bags[bag.pos] = bag
                    if not is_mystery:
                        self.revealed_bags[bag.pos] = bag

        # Purge revealed & piracy bags that disappeared from currently visible cells (picked clean) or expired
        for pos in [p for p in self.revealed_bags if p in vis and p not in cur_bag_positions]:
            del self.revealed_bags[pos]
        for pos in [
            p for p, (_, exp) in self.piracy_bags.items()
            if exp <= turn or (p in vis and p not in cur_bag_positions)
        ]:
            del self.piracy_bags[pos]

        # Prune expired bag ignores or bags that disappeared from currently visible cells
        for pos in [
            p for p, exp in self.ignored_bags.items()
            if exp <= turn or (p in vis and p not in cur_bag_positions)
        ]:
            del self.ignored_bags[pos]
        for pos in [
            p for p, exp in self.checked_mystery_bags.items()
            if exp <= turn or (p in vis and p not in cur_bag_positions)
        ]:
            del self.checked_mystery_bags[pos]
        for key in [
            k for k, exp in self.ignored_bags_by_mouse.items()
            if exp <= turn or (k[1] in vis and k[1] not in cur_bag_positions)
        ]:
            del self.ignored_bags_by_mouse[key]

    def _advance_ball_pos(self, pos: Coord, facing: str, steps: int) -> tuple[Coord, str]:
        cur = pos
        cur_f = facing
        for _ in range(steps):
            dx, dy = dir_vec(cur_f, self.y_up_sign)
            nxt = (cur[0] + dx, cur[1] + dy)
            if nxt in self.walls or nxt in self.border_cells:
                cur_f = opposite_facing(cur_f)
                dx, dy = dir_vec(cur_f, self.y_up_sign)
                nxt = (cur[0] + dx, cur[1] + dy)
                if nxt in self.walls or nxt in self.border_cells:
                    break
            cur = nxt
        return cur, cur_f

    def _same_ball_corridor(self, a_pos: Coord, a_facing: str, pos: Coord, facing: str) -> bool:
        a_vert = a_facing in ("up", "down")
        b_vert = facing in ("up", "down")
        if a_vert != b_vert:
            return False
        if a_vert:
            if a_pos[0] != pos[0]:
                return False
            y0, y1 = min(a_pos[1], pos[1]), max(a_pos[1], pos[1])
            if (y1 - y0) > 16:
                return False
            return not any((pos[0], y) in self.walls for y in range(y0 + 1, y1))
        if a_pos[1] != pos[1]:
            return False
        x0, x1 = min(a_pos[0], pos[0]), max(a_pos[0], pos[0])
        if (x1 - x0) > 16:
            return False
        return not any((x, pos[1]) in self.walls for x in range(x0 + 1, x1))

    def _predict_balls(self, state: PlayerResponse) -> None:
        self.ball_danger_cells.clear()
        self.ball_danger_edges.clear()
        cur_turn = state.turnNo

        raw_prev = [(tb.pos, tb.facing, tb.speed, tb.speed_known, tb.last_seen_turn) for tb in self.tracked_balls]

        if self.last_ball_update_turn >= 0:
            dt = cur_turn - self.last_ball_update_turn
            if dt > 10 or dt < 0:
                self.tracked_balls.clear()
                raw_prev = []
            elif dt > 0:
                for tb in self.tracked_balls:
                    tb.pos, tb.facing = self._advance_ball_pos(tb.pos, tb.facing, tb.speed * dt)
        else:
            dt = 0

        visible_balls = [t for t in state.traps if t.type == "ball"]
        visible_ball_positions = {t.pos for t in visible_balls}

        updated_balls: list[TrackedBall] = []
        for tb in self.tracked_balls:
            if (cur_turn - tb.last_seen_turn) > 10:
                continue
            if any(self._same_ball_corridor(tb.pos, tb.facing, vb.pos, vb.facing) for vb in visible_balls):
                continue
            if tb.pos in self.visible_now and tb.pos not in visible_ball_positions:
                continue
            updated_balls.append(tb)

        for vb in visible_balls:
            est_speed = 6
            speed_known = False
            if dt == 1:
                for ppos, pfac, pspeed, pknown, _ in raw_prev:
                    if self._same_ball_corridor(ppos, pfac, vb.pos, vb.facing):
                        if pknown:
                            est_speed = pspeed
                            speed_known = True
                        if pfac == vb.facing:
                            dx = vb.pos[0] - ppos[0]
                            dy = vb.pos[1] - ppos[1]
                            fx, fy = dir_vec(pfac, self.y_up_sign)
                            proj = dx * fx + dy * fy
                            if 2 <= proj <= 12:
                                est_speed = proj
                                speed_known = True
                        else:
                            for cand_sp in ((6,) if pspeed == 6 else (6, pspeed)):
                                adv_p, adv_f = self._advance_ball_pos(ppos, pfac, cand_sp)
                                if adv_p == vb.pos and adv_f == vb.facing:
                                    est_speed = cand_sp
                                    speed_known = True
                                    break
                        break
            updated_balls.append(
                TrackedBall(
                    pos=vb.pos,
                    facing=vb.facing,
                    last_seen_turn=cur_turn,
                    active=True,
                    speed=est_speed,
                    speed_known=speed_known,
                    alt_pos=None,
                    alt_facing=None,
                )
            )

        self.tracked_balls = updated_balls
        self.last_ball_update_turn = cur_turn

        # Mark corridor ahead to nearest wall (+ bounce) at speed=6 as lethal for current & next turn.
        for tb in self.tracked_balls:
            is_visible_now = tb.last_seen_turn == cur_turn
            if is_visible_now:
                # Official rule: stationary traps never spawn on a rolling ball's wall-to-wall ray
                self._mark_verified_safe(tb.pos)
                for ray_dir in (tb.facing, opposite_facing(tb.facing)):
                    rx, ry = dir_vec(ray_dir, self.y_up_sign)
                    cur_r = tb.pos
                    for _ in range(24):
                        nxt_r = (cur_r[0] + rx, cur_r[1] + ry)
                        if nxt_r in self.walls or nxt_r in self.border_cells or nxt_r not in self.walkable_cells:
                            break
                        self._mark_verified_safe(nxt_r)
                        cur_r = nxt_r
            steps_min = max(12, tb.speed * 2) if is_visible_now else max(6, tb.speed)
            self._simulate_ball_corridor_and_bounce(
                tb.pos,
                tb.facing,
                min_steps=steps_min,
                allow_unknown_bounce=is_visible_now,
                min_bounce_cells=max(3, tb.speed // 2),
            )

    def _simulate_ball_corridor_and_bounce(
        self,
        start: Coord,
        facing: str,
        min_steps: int,
        allow_unknown_bounce: bool,
        min_bounce_cells: int = 3,
    ) -> None:
        cur = start
        self.ball_danger_cells.add(cur)
        cur_facing = facing
        bounced = False
        bounce_remaining = 0
        steps_done = 0

        # Scan ahead up to min_steps, and if still inside known corridor toward a visible wall (<= 20), extend to wall + bounce.
        max_cap = 22
        while steps_done < max_cap:
            dx, dy = dir_vec(cur_facing, self.y_up_sign)
            nxt = (cur[0] + dx, cur[1] + dy)
            if nxt in self.walls or nxt in self.border_cells:
                cur_facing = opposite_facing(cur_facing)
                dx, dy = dir_vec(cur_facing, self.y_up_sign)
                nxt = (cur[0] + dx, cur[1] + dy)
                if nxt in self.walls or nxt in self.border_cells:
                    break
                bounced = True
                bounce_remaining = max(min_bounce_cells, 6 - steps_done if steps_done < 6 else min_bounce_cells)
            else:
                if bounced:
                    if bounce_remaining <= 0:
                        break
                elif steps_done >= min_steps:
                    # Keep scanning toward nearest wall only while still inside known visible walkable corridor.
                    if nxt not in self.walkable_cells:
                        break
                elif allow_unknown_bounce and nxt not in self.walkable_cells:
                    self._simulate_ball_branch_reverse(
                        cur,
                        opposite_facing(cur_facing),
                        steps_left=max(min_bounce_cells, min(6, min_steps - steps_done)),
                    )

            self.ball_danger_cells.add(nxt)
            self.ball_danger_edges.add((cur, nxt))
            self.ball_danger_edges.add((nxt, cur))
            cur = nxt
            steps_done += 1
            if bounced:
                bounce_remaining -= 1

    def _simulate_ball_branch_reverse(self, start: Coord, facing: str, steps_left: int) -> None:
        cur = start
        cur_facing = facing
        for _ in range(steps_left):
            dx, dy = dir_vec(cur_facing, self.y_up_sign)
            nxt = (cur[0] + dx, cur[1] + dy)
            if nxt in self.walls or nxt in self.border_cells:
                break
            self.ball_danger_cells.add(nxt)
            self.ball_danger_edges.add((cur, nxt))
            self.ball_danger_edges.add((nxt, cur))
            cur = nxt

    def _extract_api_map_hints(self, state: PlayerResponse) -> None:
        """Read evacCells or size=[W, H] from server response."""
        extra = getattr(state, "model_extra", None) or {}
        # Only a visible subset is returned. A guessed centre is never
        # evidence that an entire 5x5 square can be used for evacuation.
        if state.evacuationCells:
            self.confirmed_exits.update(map(to_coord, state.evacuationCells))
        if self.confirmed_exits:
            self.evac_cells = self.confirmed_exits.copy()
        for key in ("evacCells", "exitCells", "exits", "evacuation", "exit"):
            val = extra.get(key)
            if isinstance(val, list) and val:
                if isinstance(val[0], (list, tuple)) and len(val[0]) >= 2:
                    pts = {(int(p[0]), int(p[1])) for p in val if len(p) >= 2}
                    if pts:
                        self.evac_cells = pts
                        xs = [p[0] for p in pts]
                        ys = [p[1] for p in pts]
                        self.explicit_center = (sum(xs) // len(xs), sum(ys) // len(ys))
                        return
                elif isinstance(val[0], int) and len(val) >= 2:
                    cx, cy = int(val[0]), int(val[1])
                    self.explicit_center = (cx, cy)
                    self.evac_cells = {
                        (cx + dx, cy + dy) for dx in range(-2, 3) for dy in range(-2, 3)
                    }
                    return
            elif isinstance(val, dict) and "x" in val and "y" in val:
                cx, cy = int(val["x"]), int(val["y"])
                self.explicit_center = (cx, cy)
                self.evac_cells = {
                    (cx + dx, cy + dy) for dx in range(-2, 3) for dy in range(-2, 3)
                }
                return

        if self.map_size is None:
            for key in ("mapSize", "size"):
                val = extra.get(key)
                if isinstance(val, (list, tuple)) and len(val) >= 2:
                    w, h = int(val[0]), int(val[1])
                    self.map_size = (w, h)
                    if self.explicit_center is None:
                        self.explicit_center = (w // 2, h // 2)
                    break
                if isinstance(val, dict) and "width" in val and "height" in val:
                    w, h = int(val["width"]), int(val["height"])
                    self.map_size = (w, h)
                    if self.explicit_center is None:
                        self.explicit_center = (w // 2, h // 2)
                    break
                if isinstance(val, int) and val > 50:
                    self.map_size = (val, val)
                    if self.explicit_center is None:
                        self.explicit_center = (val // 2, val // 2)
                    break
            if self.map_size is None and "width" in extra and "height" in extra:
                w, h = int(extra["width"]), int(extra["height"])
                self.map_size = (w, h)
                if self.explicit_center is None:
                    self.explicit_center = (w // 2, h // 2)

        if self.explicit_center is not None and not self.evac_cells:
            cx, cy = self.explicit_center
            self.evac_cells = {
                (cx + dx, cy + dy) for dx in range(-2, 3) for dy in range(-2, 3)
            }

    def _update_center_estimate(self) -> None:
        if self.explicit_center is not None:
            self.estimated_center = self.explicit_center
        elif len(self.spawn_anchors) >= 3:
            a, b, c = self.spawn_anchors[0], self.spawn_anchors[1], self.spawn_anchors[2]
            denom = 2 * (
                a[0] * (b[1] - c[1])
                + b[0] * (c[1] - a[1])
                + c[0] * (a[1] - b[1])
            )
            if abs(denom) > 100:
                ux = (
                    (a[0] ** 2 + a[1] ** 2) * (b[1] - c[1])
                    + (b[0] ** 2 + b[1] ** 2) * (c[1] - a[1])
                    + (c[0] ** 2 + c[1] ** 2) * (a[1] - b[1])
                ) / denom
                uy = (
                    (a[0] ** 2 + a[1] ** 2) * (c[0] - b[0])
                    + (b[0] ** 2 + b[1] ** 2) * (a[0] - c[0])
                    + (c[0] ** 2 + c[1] ** 2) * (b[0] - a[0])
                ) / denom
                self.estimated_center = (round(ux), round(uy))
            else:
                self.estimated_center = (411, 411)
        elif self._max_x >= self._min_x and (self._max_x - self._min_x) >= 650 and (self._max_y - self._min_y) >= 650:
            self.estimated_center = (
                (self._min_x + self._max_x) // 2,
                (self._min_y + self._max_y) // 2,
            )
        else:
            self.estimated_center = (411, 411)

        if self.estimated_center is not None and not self.evac_cells:
            cx, cy = self.estimated_center
            self.evac_cells = {
                (cx + dx, cy + dy) for dx in range(-2, 3) for dy in range(-2, 3)
            }

        if self.estimated_center is not None:
            cx, cy = self.estimated_center
            r_est: Optional[float] = self.outer_ring_radius
            ring_from_size = (
                max(30.0, min(self.map_size) / 2.0 - 18.0)
                if (self.map_size is not None and min(self.map_size) >= 120)
                else None
            )
            if self.spawn_anchors:
                radii = [math.hypot(sx - cx, sy - cy) for sx, sy in self.spawn_anchors]
                avg_spawn_r = sum(radii) / len(radii)
                if avg_spawn_r >= 60.0:
                    # Only subtract 5.5m spawn-alcove offset when anchors sit outside the outer corridor
                    if ring_from_size is not None and avg_spawn_r <= ring_from_size + 2.0:
                        base_r = ring_from_size
                    else:
                        base_r = max(30.0, avg_spawn_r - 5.5)
                    if r_est is None or not self._ring_refined:
                        r_est = base_r
                    if not self._ring_refined and len(self.walkable_cells) >= 35:
                        low_b = base_r - 5.5
                        high_b = base_r + 4.0
                        low_sq = low_b * low_b
                        high_sq = high_b * high_b
                        band_r: list[float] = []
                        sp = self.spawn_cells
                        wsp = self.current_wave_spawn_cells
                        for px, py in self.walkable_cells:
                            if (px, py) in sp or (px, py) in wsp:
                                continue
                            dsq = (px - cx) * (px - cx) + (py - cy) * (py - cy)
                            if low_sq <= dsq <= high_sq:
                                band_r.append(math.sqrt(dsq))
                                if len(band_r) >= 180:
                                    break
                        if len(band_r) >= 35:
                            band_r.sort()
                            med_r = band_r[len(band_r) // 2]
                            r_est = max(base_r - 3.5, min(base_r + 3.5, med_r))
                            self._ring_refined = True
            if r_est is None and ring_from_size is not None:
                r_est = ring_from_size

            self.outer_ring_radius = r_est
            if self.outer_ring_only_mode and not self.convoy_mode and r_est is not None and r_est >= 40.0:
                self._ring_forbidden_sq = max(0.0, r_est - 18.0) ** 2
            else:
                self._ring_forbidden_sq = 0.0

    @property
    def ring_forbidden_radius(self) -> Optional[float]:
        """Return inner labyrinth exclusion radius R_ring - 18 (or None if unknown)."""
        if self.outer_ring_radius is None or self.outer_ring_radius < 40.0:
            return None
        return max(0.0, self.outer_ring_radius - 18.0)

    def is_forbidden_labyrinth(self, pos: Coord) -> bool:
        """Return True when `pos` lies inside dist(pos, center) < R_ring - 18."""
        if (
            not self.outer_ring_only_mode
            or self.convoy_mode
            or self._ring_forbidden_sq <= 0.0
            or self.estimated_center is None
        ):
            return False
        cx, cy = self.estimated_center
        dx = pos[0] - cx
        dy = pos[1] - cy
        return (dx * dx + dy * dy) < self._ring_forbidden_sq

    def get_ring_walkable_cells(self) -> set[Coord]:
        """Incrementally cached subset of walkable_cells outside the forbidden labyrinth (< R_ring - 18)."""
        if (
            not self.outer_ring_only_mode
            or self.convoy_mode
            or self._ring_forbidden_sq <= 0.0
            or self.estimated_center is None
        ):
            return self.walkable_cells
        if (
            self._ring_walkable_sq == self._ring_forbidden_sq
            and self._ring_walkable_epoch == self._topology_epoch
            and self._ring_walkable_len == len(self.walkable_cells)
        ):
            return self._ring_walkable_cache

        # Fast incremental update if only new walkable cells were added with same forbidden boundary
        cx, cy = self.estimated_center
        thr_sq = self._ring_forbidden_sq
        if (
            self._ring_walkable_sq == thr_sq
            and self._ring_walkable_epoch == self._topology_epoch
            and self._last_new_walkable
            and self._ring_walkable_len + len(self._last_new_walkable) == len(self.walkable_cells)
        ):
            for px, py in self._last_new_walkable:
                if (px - cx) * (px - cx) + (py - cy) * (py - cy) >= thr_sq:
                    self._ring_walkable_cache.add((px, py))
            self._ring_walkable_len = len(self.walkable_cells)
            return self._ring_walkable_cache

        self._ring_walkable_cache = {
            (px, py)
            for px, py in self.walkable_cells
            if (px - cx) * (px - cx) + (py - cy) * (py - cy) >= thr_sq
        }
        self._ring_walkable_sq = thr_sq
        self._ring_walkable_epoch = self._topology_epoch
        self._ring_walkable_len = len(self.walkable_cells)
        return self._ring_walkable_cache

    def is_trap_dangerous(self, pos: Coord, next_turn: int = 0, has_cap: bool = False) -> bool:
        """Return True if `pos` is a currently dangerous trap/teleport (respecting 5-turn cooldown in convoy mode)."""
        if self.convoy_mode and next_turn > 0 and self.is_trap_on_cooldown(pos, next_turn):
            return False
        return (
            pos in self.known_traps
            or pos in self.known_teleports
            or pos in self.hidden_traps
        )

    def is_stagnating(self, mouse_id: str) -> bool:
        hist = self.recent_positions.get(mouse_id)
        if not hist:
            return False
        if len(hist) >= 6 and len(set(list(hist)[-6:])) <= 3:
            return True
        if len(hist) >= 12 and len(set(hist)) <= 5:
            return True
        return False

    def blocked_for_mouse(
        self,
        mouse: Optional[Mouse],
        next_turn: int,
        include_balls: bool = True,
        include_traps: bool = True,
        left_spawn: Optional[bool] = None,
    ) -> set[Coord]:
        blocked = self.walls.copy()
        if self.border_cells:
            blocked.update(self.border_cells)
        if self.blocked_spawn_cells:
            blocked.update(self.blocked_spawn_cells)
        in_left_spawn = (
            left_spawn
            if left_spawn is not None
            else (mouse is not None and mouse.id in self.left_spawn_mice)
        )
        if in_left_spawn:
            if self.spawn_cells:
                blocked.update(self.spawn_cells)
            if self.current_wave_spawn_cells:
                blocked.update(self.current_wave_spawn_cells)
        if include_traps:
            if self.convoy_mode:
                # Only block traps on cooldown-free active turns if strict blocking requested; cooldown traps stay free!
                for tpos in self.known_traps | self.known_teleports:
                    if self.is_trap_active(tpos, next_turn):
                        blocked.add(tpos)
            else:
                if self.known_traps:
                    blocked.update(self.known_traps)
                if self.known_teleports:
                    blocked.update(self.known_teleports)
        if self.temp_blocked_cells:
            expired = [pos for pos, exp in self.temp_blocked_cells.items() if next_turn >= exp]
            for pos in expired:
                del self.temp_blocked_cells[pos]
            blocked.update(self.temp_blocked_cells.keys())
        if include_balls:
            if self.ball_danger_cells:
                blocked.update(self.ball_danger_cells)
            if self.ball_hotspots:
                exp_hot = [pos for pos, exp in self.ball_hotspots.items() if next_turn >= exp]
                for pos in exp_hot:
                    del self.ball_hotspots[pos]
                blocked.update(self.ball_hotspots.keys())
        return blocked

    def get_connected_component_bundle(
        self,
        start: Coord,
        left_spawn: bool,
        center: Optional[Coord],
    ) -> tuple[set[Coord], list[Coord], set[Coord], dict[str, Any]]:
        """Incrementally maintain and return (comp, comp_active, comp_active_set, entry_dict)."""
        # Fallback invalidation if walkable_cells was mutated directly outside update().
        if len(self.walkable_cells) != self._post_update_walkable_len:
            self._topology_epoch += 1
            self._frontier_epoch += 1
            self._comp_cache.clear()
            self._pending_walkable_by_mode.clear()
            self._post_update_walkable_len = len(self.walkable_cells)

        spawn_sig = (
            (len(self.spawn_cells), len(self.current_wave_spawn_cells), self.expedition_id)
            if left_spawn
            else (0, 0, 0)
        )
        entries = self._comp_cache.get(left_spawn)
        if entries and (
            entries[0]["epoch"] != self._topology_epoch or entries[0]["spawn_sig"] != spawn_sig
        ):
            self._comp_cache.pop(left_spawn, None)
            self._pending_walkable_by_mode.pop(left_spawn, None)
            entries = None

        c_blocked_cache: Optional[set[Coord]] = None

        def _get_c_blocked() -> set[Coord]:
            nonlocal c_blocked_cache
            if c_blocked_cache is None:
                cb = self.walls.copy()
                if self.border_cells:
                    cb.update(self.border_cells)
                if self.blocked_spawn_cells:
                    cb.update(self.blocked_spawn_cells)
                if not self.convoy_mode:
                    if self.known_traps:
                        cb.update(self.known_traps)
                    if self.known_teleports:
                        cb.update(self.known_teleports)
                if left_spawn:
                    if self.spawn_cells:
                        cb.update(self.spawn_cells)
                    if self.current_wave_spawn_cells:
                        cb.update(self.current_wave_spawn_cells)
                c_blocked_cache = cb
            return c_blocked_cache

        pending = self._pending_walkable_by_mode.get(left_spawn)
        if entries and pending:
            c_blocked = _get_c_blocked()
            walkable = self.walkable_cells
            evac = self.evac_cells
            tp_links = self.teleport_links
            expanded_any = False
            for ent in entries:
                comp = ent["comp"]
                q: deque[Coord] = deque()
                for u in pending:
                    if u in comp or u in c_blocked:
                        continue
                    ux, uy = u
                    if (
                        (ux + 1, uy) in comp
                        or (ux - 1, uy) in comp
                        or (ux, uy + 1) in comp
                        or (ux, uy - 1) in comp
                    ):
                        comp.add(u)
                        q.append(u)
                if q:
                    expanded_any = True
                    while q:
                        cx, cy = q.popleft()
                        for dx, dy in _ORTHO_OFFSETS:
                            nb = (cx + dx, cy + dy)
                            if (
                                nb not in comp
                                and (nb in walkable or nb in evac)
                                and nb not in c_blocked
                            ):
                                comp.add(nb)
                                q.append(nb)
                        tp_dst = tp_links.get((cx, cy))
                        if (
                            tp_dst is not None
                            and tp_dst not in comp
                            and tp_dst not in c_blocked
                            and (tp_dst in walkable or tp_dst in evac)
                        ):
                            comp.add(tp_dst)
                            q.append(tp_dst)
            pending.clear()
            # Deduplicate if newly revealed cells merged previously disconnected components.
            if expanded_any and len(entries) > 1:
                merged: list[dict[str, Any]] = []
                for ent in entries:
                    hit_existing = None
                    c_set = ent["comp"]
                    for m_ent in merged:
                        # Any shared node proves components merged; test one arbitrary anchor.
                        anchor = next(iter(c_set))
                        if anchor in m_ent["comp"]:
                            hit_existing = m_ent
                            break
                    if hit_existing is not None:
                        hit_existing["comp"] |= c_set
                        hit_existing["front_epoch"] = -1
                    else:
                        merged.append(ent)
                entries = merged
                self._comp_cache[left_spawn] = entries

        target_entry: Optional[dict[str, Any]] = None
        if entries:
            for ent in entries:
                if start in ent["comp"]:
                    target_entry = ent
                    break

        if target_entry is None:
            # Inline component BFS to keep zero circular import between world.py and pathfinding.py.
            c_blocked = _get_c_blocked().copy()
            c_blocked.discard(start)
            walkable = self.walkable_cells
            evac = self.evac_cells
            tp_links = self.teleport_links
            comp: set[Coord] = {start}
            q_init: deque[Coord] = deque([start])
            while q_init:
                cx, cy = q_init.popleft()
                for dx, dy in _ORTHO_OFFSETS:
                    nb = (cx + dx, cy + dy)
                    if (
                        nb not in comp
                        and (nb in walkable or nb in evac)
                        and nb not in c_blocked
                    ):
                        comp.add(nb)
                        q_init.append(nb)
                tp_dst = tp_links.get((cx, cy))
                if (
                    tp_dst is not None
                    and tp_dst not in comp
                    and tp_dst not in c_blocked
                    and (tp_dst in walkable or tp_dst in evac)
                ):
                    comp.add(tp_dst)
                    q_init.append(tp_dst)
            target_entry = {
                "epoch": self._topology_epoch,
                "spawn_sig": spawn_sig,
                "comp": comp,
                "front_epoch": -1,
                "comp_size": len(comp),
                "comp_active": [],
                "comp_active_set": set(),
                "comp_raw": None,
            }
            self._comp_cache.setdefault(left_spawn, []).append(target_entry)

        comp = target_entry["comp"]
        if (
            target_entry["front_epoch"] != self._frontier_epoch
            or target_entry["comp_size"] != len(comp)
        ):
            dead = self.dead_ends
            active = self.active_frontiers
            if len(active) <= len(comp):
                comp_active = [f for f in active if f in comp and f not in dead]
            else:
                comp_active = [f for f in comp if f in active and f not in dead]
            if center is not None and len(comp_active) > 1:
                cx, cy = center
                comp_active.sort(key=lambda f: abs(f[0] - cx) + abs(f[1] - cy))
            target_entry["comp_active"] = comp_active
            target_entry["comp_active_set"] = set(comp_active)
            target_entry["comp_raw"] = None
            target_entry["front_epoch"] = self._frontier_epoch
            target_entry["comp_size"] = len(comp)

        return comp, target_entry["comp_active"], target_entry["comp_active_set"], target_entry

    def get_component_raw_frontiers(
        self, entry: dict[str, Any], center: Optional[Coord]
    ) -> list[Coord]:
        cached = entry.get("comp_raw")
        if cached is not None and entry.get("front_epoch") == self._frontier_epoch:
            return cached
        comp = entry["comp"]
        dead = self.dead_ends
        raw = self.raw_frontier_cells
        if len(raw) <= len(comp):
            comp_raw = [f for f in raw if f in comp and f not in dead]
        else:
            comp_raw = [f for f in comp if f in raw and f not in dead]
        if center is not None and len(comp_raw) > 1:
            cx, cy = center
            comp_raw.sort(key=lambda f: abs(f[0] - cx) + abs(f[1] - cy))
        entry["comp_raw"] = comp_raw
        return comp_raw

    def frontier_is_wall_shadow(self, pos: Coord, unknown_cell: Coord, max_scan: int = 12) -> bool:
        """Return True if `unknown_cell` lies in the occlusion shadow of a straight corridor wall."""
        x, y = pos
        ux, uy = unknown_cell
        dx, dy = ux - x, uy - y
        if dy != 0 and dx == 0:
            perp_dirs = ((-1, 0), (1, 0))
        elif dx != 0 and dy == 0:
            perp_dirs = ((0, -1), (0, 1))
        else:
            return False

        walkable = self.walkable_cells
        walls = self.walls
        borders = self.border_cells
        spawns = self.blocked_spawn_cells
        for px, py in perp_dirs:
            for k in range(1, max_scan + 1):
                corridor_cell = (x + px * k, y + py * k)
                side_cell = (ux + px * k, uy + py * k)
                if corridor_cell not in walkable:
                    break
                if side_cell in walls or side_cell in borders or side_cell in spawns:
                    return True
                if side_cell in walkable:
                    break
        return False

    def has_open_unknown_neighbor(self, pos: Coord) -> bool:
        """Return True if `pos` has an unknown neighbor that is NOT a corridor wall shadow."""
        known = self.known_cells
        x, y = pos
        for nx, ny in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
            if (nx, ny) not in known and not self.frontier_is_wall_shadow(pos, (nx, ny)):
                return True
        return False

    def get_frontiers(self, blocked: set[Coord], only_open: bool = False) -> list[Coord]:
        """Return cached frontier cells excluding dead_ends and currently `blocked` coordinates."""
        src = self.active_frontiers if only_open else self.raw_frontier_cells
        if not src:
            return []
        if not blocked and not self.dead_ends:
            return list(src)
        return [p for p in src if p not in blocked and p not in self.dead_ends]

    def expedition_age(self, turn_no: int) -> int:
        return max(0, turn_no - self.expedition_start_turn)