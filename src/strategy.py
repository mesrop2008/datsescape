"""Armored Convoy strategy (coins + safe escort to center EXIT) with Phase 4-5 dash engine."""

from __future__ import annotations

import itertools
import math
import time
from collections import deque
from dataclasses import dataclass
from typing import Optional

from .models import CommandMouse, CommandPlayer, Coord, EnemyMouse, LootBag, Mouse, PlayerResponse
from .pathfinding import (
    ORTHO_DIRS,
    LocalScanResult,
    astar_to_any,
    astar_toward_point,
    local_bfs_scan,
)
from .world import WorldMemory, dir_vec, manhattan, opposite_facing, to_coord, vec_to_facing


class MouseRole:
    SPAWN_EXIT = "SPAWN_EXIT"
    HUNTER = "HUNTER"
    FLANKER = "FLANKER"
    SUPPORT_BACKLINE = "SUPPORT_BACKLINE"
    PACK_PATROL = "PACK_PATROL"
    COURIER = "COURIER"
    SAPPER = "SAPPER"
    ESCORT = "ESCORT"


@dataclass
class DashCandidate:
    mouse: Mouse
    enemy: EnemyMouse
    path: list[Coord]
    stop_cell: Coord
    damage: int
    use_boost: bool
    pre_cell_score: float
    side_slot: str = "side_1"


@dataclass
class EncircleAssignment:
    mouse_id: str
    enemy: EnemyMouse
    pred_pos: Coord
    slot_name: str
    needed_facing: str
    stop_cell: Coord


@dataclass
class FocusTargetPlan:
    enemy: EnemyMouse
    predicted_pos: Coord
    score: float
    dashers: list[DashCandidate]
    total_post_armor_dmg: int
    guaranteed_kill: bool
    nearby_enemy_allies: int
    nearby_ready_enemies: int
    third_party_ready: int
    third_party_max_dmg: int
    threatens_courier: bool = False
    is_piracy_target: bool = False
    in_brawl: bool = False


def _wrap_angle(delta: float) -> float:
    return (delta + math.pi) % (2.0 * math.pi) - math.pi


def _strike_damage_facings(attacker_facing: str, target_facing: str) -> int:
    """Compute exact strike damage from attacker head facing relative to target head facing."""
    if attacker_facing == target_facing:
        return 50
    if attacker_facing == opposite_facing(target_facing):
        return 20
    return 30


def _strike_damage(attacker_facing: str, enemy: EnemyMouse) -> int:
    return _strike_damage_facings(attacker_facing, enemy.facing)


def classify_side_slot(
    attacker_facing: str, enemy_facing: str, y_up_sign: int = -1
) -> str:
    """Map attacker facing relative to enemy.facing into one of 4 unique stop_cell slots."""
    if attacker_facing == enemy_facing:
        return "back"
    if attacker_facing == opposite_facing(enemy_facing):
        return "front"
    fx, fy = dir_vec(attacker_facing, y_up_sign)
    efx, efy = dir_vec(enemy_facing, y_up_sign)
    return "side_1" if (efx * fy - efy * fx) > 0 else "side_2"


def slot_required_facing(
    slot_name: str, enemy_facing: str, y_up_sign: int = -1
) -> str:
    """Return exact attacker head facing corresponding to a surround side slot."""
    if slot_name == "back":
        return enemy_facing
    if slot_name == "front":
        return opposite_facing(enemy_facing)
    efx, efy = dir_vec(enemy_facing, y_up_sign)
    # Inverse of classify_side_slot determinant: efx*fy - efy*fx > 0 -> fx=-efy, fy=efx
    if slot_name == "side_1":
        sdx, sdy = -efy, efx
    else:
        sdx, sdy = efy, -efx
    return vec_to_facing(sdx, sdy, y_up_sign) or enemy_facing


def assign_surround_volley(
    enemy: EnemyMouse,
    dash_candidates: list[DashCandidate],
    reserved_stop_cells: set[Coord],
    assigned_mouse_ids: set[str],
    ready_threat_enemies: list[EnemyMouse],
    other_targets_count: Optional[dict[str, int]] = None,
    third_party_ready: int = 0,
    third_party_max_dmg: int = 0,
    nearby_ready_enemies: int = 0,
    n_pack_fighters: int = 5,
    used_boost_count: int = 0,
    max_boosts_per_turn: int = 2,
    ready_pos_to_id: Optional[dict[Coord, str]] = None,
    n_alive_mice: int = 5,
    minority_flee: bool = False,
    enemy_cells: Optional[set[Coord]] = None,
    brawl_free_only: bool = False,
) -> list[DashCandidate]:
    """Select at most 1 best dasher per surround slot (back/side_1/side_2/front) with strict lethality.

    Enforces Phase 4 stop_cell uniqueness, non-dashing ally & enemy start-cell safety, strict
    lethality (20-HP 1-attacker limit, opposite sides for 2-mouse kills), and prefers high-damage
    back/side strikes over front hits in multi-team brawls so our team beats third-party damage.
    """
    has_armor = enemy.equipment.armor > 0
    if minority_flee and (enemy.hp > 20 or has_armor):
        return []
    ready_pos_map = ready_pos_to_id or {}
    blocked_enemies = set(enemy_cells or ())
    contested_brawl = brawl_free_only or third_party_ready > 0
    slot_best: dict[str, DashCandidate] = {}
    for dc in dash_candidates:
        if dc.mouse.id in assigned_mouse_ids or dc.stop_cell in reserved_stop_cells:
            continue
        if dc.stop_cell in blocked_enemies:
            continue
        if dc.use_boost and (used_boost_count >= max_boosts_per_turn or dc.mouse.pocket.cheese < 2):
            continue
        if brawl_free_only and dc.use_boost:
            continue
        occ_id = ready_pos_map.get(dc.stop_cell)
        occ_pen = 1 if (occ_id is not None and occ_id != dc.mouse.id and occ_id not in assigned_mouse_ids) else 0
        slot = dc.side_slot
        cur = slot_best.get(slot)
        key = (
            occ_pen,
            1 if dc.use_boost else 0,
            0 if dc.mouse.hp > 45 else 1,
            len(dc.path),
            -dc.mouse.hp,
            -dc.pre_cell_score,
        )
        if cur is None:
            slot_best[slot] = dc
        else:
            cur_occ = ready_pos_map.get(cur.stop_cell)
            cur_occ_pen = 1 if (cur_occ is not None and cur_occ != cur.mouse.id and cur_occ not in assigned_mouse_ids) else 0
            cur_key = (
                cur_occ_pen,
                1 if cur.use_boost else 0,
                0 if cur.mouse.hp > 45 else 1,
                len(cur.path),
                -cur.mouse.hp,
                -cur.pre_cell_score,
            )
            if key < cur_key:
                slot_best[slot] = dc

    winners = list(slot_best.values())
    if not winners:
        return []

    other_cnt = other_targets_count or {}

    def _pessimistic_dmg(subset: tuple[DashCandidate, ...]) -> int:
        total = sum(x.damage for x in subset)
        if has_armor:
            return total - max(x.damage for x in subset)
        return total

    def _optimistic_dmg(subset: tuple[DashCandidate, ...]) -> int:
        if not has_armor:
            return sum(x.damage for x in subset)
        return sum(x.damage for x in subset) - min(x.damage for x in subset)

    def _worst_turn_dmg(subset: tuple[DashCandidate, ...]) -> int:
        worst = 10**9
        for cand_f in ("up", "down", "left", "right"):
            dmgs = [_strike_damage_facings(x.mouse.facing, cand_f) for x in subset]
            tot = sum(dmgs) - max(dmgs) if has_armor else sum(dmgs)
            if tot < worst:
                worst = tot
        return worst

    # Filter out wolves that would dive recklessly
    def _near_ready_at_stop(dc: DashCandidate) -> int:
        sx, sy = dc.stop_cell
        return sum(
            1
            for oe in ready_threat_enemies
            if oe.id != enemy.id and abs(oe.pos[0] - sx) + abs(oe.pos[1] - sy) <= 7
        )

    if minority_flee:
        winners = [x for x in winners if _near_ready_at_stop(x) == 0 and not x.use_boost]
        if not winners:
            return []

    # Search exact minimal sufficient lethal subset across <= 4 slot winners (stop adding once >= enemy.hp!)
    req_beat = (
        max(enemy.hp, third_party_max_dmg + 1) if third_party_ready > 0 else enemy.hp
    )
    best_lethal: Optional[tuple[DashCandidate, ...]] = None
    best_lethal_rank: Optional[tuple] = None

    k_max = 1 if (enemy.hp <= 20 and not has_armor) else len(winners)
    for size in range(1, k_max + 1):
        for comb in itertools.combinations(winners, size):
            if sum(1 for x in comb if x.use_boost) + used_boost_count > max_boosts_per_turn:
                continue
            dashing_after = assigned_mouse_ids | {x.mouse.id for x in comb}
            if any(
                (occ_id := ready_pos_map.get(x.stop_cell)) is not None
                and occ_id != x.mouse.id
                and occ_id not in dashing_after
                for x in comb
            ):
                continue
            p_dmg = _pessimistic_dmg(comb)
            o_dmg = _optimistic_dmg(comb)
            if has_armor:
                # Strict pessimistic kill preferred; allow ordered-breaker kill when >= 3 sides break 1-hit armor
                if o_dmg < enemy.hp or (p_dmg < enemy.hp and size < 3):
                    continue
            elif p_dmg < enemy.hp:
                continue

            # Avoid suicidal fragile dives into nearby ready enemies (especially in brawls or <= 2 alive mice)
            if any(
                (
                    _near_ready_at_stop(x) >= 2
                    or (n_alive_mice <= 2 and _near_ready_at_stop(x) >= 1 and enemy.hp > 20)
                )
                and x.mouse.equipment.armor == 0
                and x.mouse.hp <= 55
                for x in comb
            ):
                continue
            if brawl_free_only and any(
                _near_ready_at_stop(x) >= 1 and (x.mouse.hp <= 55 or _near_ready_at_stop(x) >= 2)
                for x in comb
            ):
                continue

            arm_miss = 0 if p_dmg >= enemy.hp else 1
            w_turn = _worst_turn_dmg(comb) if size == 2 else p_dmg
            turn_safe = 0 if w_turn >= enemy.hp else 1
            slots_set = {x.side_slot for x in comb}
            opposite_pair = (
                0 if (size == 2 and slots_set in ({"back", "front"}, {"side_1", "side_2"})) else 1
            )
            occ_stops = sum(
                1
                for x in comb
                if (oid := ready_pos_map.get(x.stop_cell)) is not None and oid != x.mouse.id
            )
            beats_third = 0 if p_dmg >= req_beat else 1
            front_hits = sum(1 for x in comb if x.side_slot == "front")
            active_third = third_party_ready > 0
            rank = (
                arm_miss,
                len(comb),
                turn_safe if size == 2 else 0,
                opposite_pair if size == 2 else 0,
                -w_turn if size == 2 else 0,
                occ_stops,
                beats_third,
                front_hits if active_third else 0,
                -p_dmg if active_third else 0,
                sum(1 for x in comb if x.use_boost),
                sum(other_cnt.get(x.mouse.id, 0) for x in comb),
                sum(len(x.path) for x in comb),
                -o_dmg,
            )
            if best_lethal_rank is None or rank < best_lethal_rank:
                best_lethal_rank = rank
                best_lethal = comb
        if best_lethal is not None and (not has_armor or best_lethal_rank[0] == 0):
            break

    if best_lethal is not None:
        return list(best_lethal)

    return []


def _unverified_step_cost(mouse: Mouse) -> float:
    """Weighted step cost on unverified cells to prefer already-proven outer ring lanes."""
    if mouse.hp <= 50 and mouse.equipment.cap == 0:
        return 14.0
    return 3.0


def plan_legal_dash(
    mouse: Mouse,
    enemy: EnemyMouse,
    known_cells: set[Coord],
    blocked_cells: set[Coord],
    allow_boost: bool = False,
    y_up_sign: int = -1,
) -> Optional[tuple[list[Coord], bool, int, Coord]]:
    """Plan a strictly legal dash matching DatsEscape_2.pdf rules.

    Checks:
    - mouse.dashCooldown == 0, mouse.id in enemy.seenBy, enemy.immunityTurns == 0
    - stop_cell = enemy.position - dir_vector[mouse.facing] (facing does not change on dash)
    - stop_cell must be passable (in known_cells or == mouse.pos) and not in blocked_cells
    - shortest BFS path inside known_cells (excluding blocked_cells) within dash_range (or boosted_dash_range)
    - boost=True is returned ONLY when allow_boost, cheese >= 1, and steps > base dash_range

    Returns (path_ending_at_enemy_pos, use_boost, dmg, stop_cell) or None.
    """
    if mouse.dashCooldown > 0 or enemy.immunityTurns > 0 or mouse.id not in enemy.seenBy:
        return None

    enemy_pos = enemy.pos
    fx, fy = dir_vec(mouse.facing, y_up_sign)
    stop_cell = (enemy_pos[0] - fx, enemy_pos[1] - fy)

    if stop_cell == enemy_pos or stop_cell in blocked_cells:
        return None

    start = mouse.pos
    if stop_cell != start and stop_cell not in known_cells:
        return None

    dmg = _strike_damage_facings(mouse.facing, enemy.facing)
    base_max = mouse.dash_range  # 8 + 2*boots
    can_boost = allow_boost and mouse.pocket.cheese >= 1
    max_steps = mouse.boosted_dash_range if can_boost else base_max  # +3 when boosted

    if start == stop_cell:
        return ([enemy_pos], False, dmg, stop_cell)

    if abs(start[0] - stop_cell[0]) + abs(start[1] - stop_cell[1]) > max_steps:
        return None

    queue: deque[Coord] = deque([start])
    dist: dict[Coord, int] = {start: 0}
    came_from: dict[Coord, Coord] = {}

    while queue:
        cur = queue.popleft()
        cur_d = dist[cur]
        if cur_d >= max_steps:
            continue
        cx, cy = cur
        nxt_d = cur_d + 1
        for dx, dy in ORTHO_DIRS:
            nxt = (cx + dx, cy + dy)
            if nxt in dist or nxt in blocked_cells or nxt == enemy_pos:
                continue
            if nxt not in known_cells:
                continue
            dist[nxt] = nxt_d
            came_from[nxt] = cur
            if nxt == stop_cell:
                rev: list[Coord] = []
                back = stop_cell
                while back != start:
                    rev.append(back)
                    back = came_from[back]
                rev.reverse()
                use_boost = len(rev) > base_max
                rev.append(enemy_pos)
                return (rev, use_boost, dmg, stop_cell)
            queue.append(nxt)

    return None


class BotStrategy:
    """Armored Convoy strategy (default) with preserved Phase 4-5 dashes, Phase 3 defense, and Wolfpack option."""

    def __init__(
        self,
        total_turns: int = 900,
        explicit_center: Optional[Coord] = None,
        enable_ring_runner: bool = False,
        strategy_mode: Optional[str] = None,
    ) -> None:
        self.total_turns = total_turns
        self.enable_ring_runner = enable_ring_runner
        if strategy_mode is None:
            self.strategy_mode = "wolfpack" if enable_ring_runner else "convoy"
        else:
            self.strategy_mode = strategy_mode
        is_wolfpack = self.strategy_mode == "wolfpack"
        self.world = WorldMemory(
            explicit_center=explicit_center,
            outer_ring_only_mode=is_wolfpack,
            convoy_mode=not is_wolfpack,
        )

        self.mouse_states: dict[str, str] = {}
        self.convoy_roles: dict[str, str] = {}
        self.prev_targets: dict[str, Coord] = {}
        self.pack_dir: int = 0  # +1 CW / -1 CCW around center along outer ring
        self.last_dir_flip_turn: int = -100
        self.pack_stall_turns: int = 0
        self.prev_pack_center: Optional[Coord] = None
        self.primary_target_id: Optional[str] = None
        self.secondary_target_id: Optional[str] = None
        self.wave_initial_count: int = 0
        self.wave_evacuated_count: int = 0

        # Track estimated score so recall obeys strict ceil(S * 0.005 * L) anti-wipe preservation
        self.estimated_score: int = 0
        self._wave_losses: int = 0
        self._prev_alive_count: int = 0
        self._prev_lethal_dashes: list[
            tuple[str, Coord, int, int, int, int, int, int, int, int]
        ] = []  # (enemy_id, pos, hp, our_dmg, coins, cheese, armor, belt, boots, cap)
        self.pack_center_history: deque[tuple[int, Coord]] = deque(maxlen=12)
        self.forced_march_until_turn: int = -1
        self._crippled_turns: int = 0
        self._blind_exit_mice: set[str] = set()
        self._cached_convoy_paths: dict[str, tuple[Coord, list[Coord], int]] = {}
        self.convoy_center_history: deque[tuple[int, Coord]] = deque(maxlen=12)
        self.convoy_reroute_until_turn: int = -1

    def _reset_round_strategy(self) -> None:
        self.mouse_states.clear()
        self.convoy_roles.clear()
        self.prev_targets.clear()
        self.pack_dir = 0
        self.last_dir_flip_turn = -100
        self.pack_stall_turns = 0
        self.prev_pack_center = None
        self.primary_target_id = None
        self.secondary_target_id = None
        self.wave_initial_count = 0
        self.wave_evacuated_count = 0
        self.estimated_score = 0
        self._wave_losses = 0
        self._prev_alive_count = 0
        self._prev_lethal_dashes.clear()
        self.pack_center_history.clear()
        self.forced_march_until_turn = -1
        self._crippled_turns = 0
        self._blind_exit_mice.clear()
        self._cached_convoy_paths.clear()
        self.convoy_center_history.clear()
        self.convoy_reroute_until_turn = -1

    def _reset_wave_strategy(self) -> None:
        """Reset all wave-level targets and pack direction upon a new wave spawn."""
        self.mouse_states.clear()
        self.convoy_roles.clear()
        self.prev_targets.clear()
        self.pack_dir = 0
        self.last_dir_flip_turn = -100
        self.pack_stall_turns = 0
        self.prev_pack_center = None
        self.primary_target_id = None
        self.secondary_target_id = None
        self.wave_initial_count = 0
        self.wave_evacuated_count = 0
        self._wave_losses = 0
        self.pack_center_history.clear()
        self.forced_march_until_turn = -1
        self._crippled_turns = 0
        self._blind_exit_mice.clear()
        self._cached_convoy_paths.clear()
        self.convoy_center_history.clear()
        self.convoy_reroute_until_turn = -1

    def _record_dash_outcome(self, enemy: EnemyMouse, our_dmg: int) -> None:
        self._prev_lethal_dashes.append(
            (
                enemy.id,
                enemy.pos,
                enemy.hp,
                our_dmg,
                enemy.pocket.coins,
                enemy.pocket.cheese,
                enemy.equipment.armor,
                enemy.equipment.belt,
                enemy.equipment.boots,
                enemy.equipment.cap,
            )
        )

    def _update_score_estimate(self, state: PlayerResponse) -> None:
        if self._prev_lethal_dashes:
            visible_enemy_ids = {e.id for e in state.enemy}
            vis_cells = self.world.visible_now
            for eid, epos, ehp, dmg, e_coins, e_ch, e_arm, e_belt, e_bts, e_cap in self._prev_lethal_dashes:
                if dmg >= ehp and eid not in visible_enemy_ids:
                    if epos in vis_cells:
                        self.estimated_score += 1
                    has_drop = (e_coins + e_ch + e_arm + e_belt + e_bts + e_cap) > 0
                    if self.strategy_mode == "convoy" and has_drop:
                        bag_present = epos in self.world.bags
                        if bag_present or (epos not in vis_cells and e_coins >= 3):
                            drop_bag = LootBag(
                                position=[epos[0], epos[1]],
                                coins=e_coins,
                                cheese=e_ch,
                                armor=e_arm,
                                belt=e_belt,
                                boots=e_bts,
                                cap=e_cap,
                            )
                            self.world.revealed_bags[epos] = drop_bag
                            self.world.bags[epos] = drop_bag
                            if e_coins >= 3:
                                self.world.piracy_bags[epos] = (drop_bag, state.turnNo + 25)
            self._prev_lethal_dashes.clear()

        cur_alive = len(state.mice)
        for mv in state.moves:
            if not mv.alive and mv.reason == "":
                self.wave_evacuated_count += 1
        if self._prev_alive_count > cur_alive:
            self._wave_losses += self._prev_alive_count - cur_alive
        if cur_alive == 0 and self._wave_losses > 0 and self.estimated_score > 0:
            penalty = math.ceil(self.estimated_score * 0.005 * self._wave_losses)
            self.estimated_score = max(0, self.estimated_score - penalty)
            self._wave_losses = 0
        self._prev_alive_count = cur_alive
        if 1 <= cur_alive <= 2 and all(m.hp <= 30 and m.pocket.cheese == 0 for m in state.mice):
            self._crippled_turns += 1
        else:
            self._crippled_turns = 0

    def _mouse_on_ring_corridor(
        self, mouse: Mouse, center: Optional[Coord], ring_r: Optional[float]
    ) -> bool:
        if center is None or ring_r is None:
            return mouse.id in self.world.left_spawn_mice
        if mouse.id in self.world.left_spawn_mice:
            return True
        r = math.hypot(mouse.pos[0] - center[0], mouse.pos[1] - center[1])
        return r <= ring_r + 3.5

    def _is_enemy_in_ring_zone(
        self,
        enemy: EnemyMouse,
        center: Optional[Coord],
        ring_r: Optional[float],
    ) -> bool:
        if center is None or ring_r is None:
            return True
        if self.world.is_forbidden_labyrinth(enemy.pos):
            return False
        er = math.hypot(enemy.pos[0] - center[0], enemy.pos[1] - center[1])
        if er >= ring_r - 12.0:
            return True
        return enemy.hp <= 50 and er >= ring_r - 17.5

    def _predict_enemy_pos_phase7(self, enemy: EnemyMouse) -> Coord:
        """Estimate where an enemy moves in Phase 7 for next-turn backstab positioning (NEVER for current dash!)."""
        if self.world.enemy_afk_turns.get(enemy.id, 0) >= 2:
            return enemy.pos

        cur = enemy.pos
        walked = [to_coord(p) for p in enemy.walked] if enemy.walked else []
        move_dx, move_dy = dir_vec(enemy.facing, self.world.y_up_sign)
        est_steps = min(5, max(2, enemy.speed))

        if len(walked) >= 2:
            dx_net = cur[0] - walked[0][0]
            dy_net = cur[1] - walked[0][1]
            if dx_net != 0 or dy_net != 0:
                est_steps = max(2, min(enemy.speed, abs(dx_net) + abs(dy_net)))
                if abs(dx_net) >= abs(dy_net) and dx_net != 0:
                    move_dx, move_dy = (1 if dx_net > 0 else -1), 0
                elif dy_net != 0:
                    move_dx, move_dy = 0, (1 if dy_net > 0 else -1)
        elif not walked:
            est_steps = min(enemy.speed, 4 if enemy.dashCooldown == 0 else 5)

        walkable = self.world.walkable_cells
        walls = self.world.walls | self.world.border_cells | self.world.blocked_spawn_cells
        pos = cur
        center = self.world.estimated_center
        ring_r = self.world.outer_ring_radius

        for _ in range(min(est_steps, 5)):
            nxt = (pos[0] + move_dx, pos[1] + move_dy)
            if (
                nxt in walls
                or nxt in self.world.known_traps
                or nxt in self.world.known_teleports
                or self.world.is_forbidden_labyrinth(nxt)
            ):
                best_slide: Optional[Coord] = None
                best_err = float("inf")
                for sdx, sdy in ORTHO_DIRS:
                    if (sdx, sdy) == (-move_dx, -move_dy):
                        continue
                    sn = (pos[0] + sdx, pos[1] + sdy)
                    if (
                        sn in walls
                        or sn in self.world.known_traps
                        or self.world.is_forbidden_labyrinth(sn)
                    ):
                        continue
                    if walkable and sn not in walkable:
                        continue
                    err = (
                        abs(math.hypot(sn[0] - center[0], sn[1] - center[1]) - ring_r)
                        if (center is not None and ring_r is not None)
                        else 0.0
                    )
                    if err < best_err:
                        best_err = err
                        best_slide = sn
                if best_slide is None:
                    break
                move_dx, move_dy = best_slide[0] - pos[0], best_slide[1] - pos[1]
                pos = best_slide
            else:
                if walkable and nxt not in walkable and nxt in self.world.known_cells:
                    break
                pos = nxt
        return pos

    def _update_pack_direction_and_cohesion(
        self,
        state: PlayerResponse,
        ring_enemies: list[EnemyMouse],
        center: Optional[Coord],
        ring_r: Optional[float],
    ) -> tuple[Coord, float, dict[str, float]]:
        """Compute pack_center, angular spread, and shared clockwise/CCW ring direction (scales for 5 or 10 mice)."""
        active_mice = [
            m for m in state.mice if self._mouse_on_ring_corridor(m, center, ring_r)
        ] or list(state.mice)
        px = sum(m.pos[0] for m in active_mice) // len(active_mice)
        py = sum(m.pos[1] for m in active_mice) // len(active_mice)
        pack_center = (px, py)

        if self.prev_pack_center is not None and manhattan(pack_center, self.prev_pack_center) <= 2:
            self.pack_stall_turns += 1
        else:
            self.pack_stall_turns = 0
        self.prev_pack_center = pack_center

        if center is None or ring_r is None:
            if self.pack_dir == 0:
                self.pack_dir = 1
            self.pack_center_history.append((state.turnNo, pack_center))
            return pack_center, 0.0, {m.id: 0.0 for m in state.mice}

        cx, cy = center
        theta_pack = math.atan2(pack_center[1] - cy, pack_center[0] - cx)

        # Anti-stall detection: if pack_center moved < 18 cells over 6-8 turns (even with 1-2 mice), force 7-turn march
        exp_age = self.world.expedition_age(state.turnNo)
        on_ring_now = any(self._mouse_on_ring_corridor(m, center, ring_r) for m in state.mice)
        if on_ring_now:
            if state.turnNo > self.forced_march_until_turn and exp_age >= 6:
                ref_old: Optional[Coord] = None
                for t_old, p_old in self.pack_center_history:
                    dt_hist = state.turnNo - t_old
                    if 6 <= dt_hist <= 8:
                        ref_old = p_old
                        break
                if ref_old is not None:
                    theta_old = math.atan2(ref_old[1] - cy, ref_old[0] - cx)
                    ring_disp = abs(_wrap_angle(theta_pack - theta_old)) * ring_r
                    if ring_disp < 18.0 or manhattan(pack_center, ref_old) < 18:
                        self.forced_march_until_turn = state.turnNo + 7
                        self.pack_center_history.clear()
            self.pack_center_history.append((state.turnNo, pack_center))

        if self.pack_dir == 0:
            if ring_enemies:
                cw_score = 0.0
                ccw_score = 0.0
                for e in ring_enemies:
                    if e.immunityTurns > 2:
                        continue
                    te = math.atan2(e.pos[1] - cy, e.pos[0] - cx)
                    dth = _wrap_angle(te - theta_pack)
                    wt = (180.0 if e.hp <= 50 else 80.0) / max(4.0, abs(dth) * ring_r)
                    if dth >= 0:
                        cw_score += wt
                    else:
                        ccw_score += wt
                if cw_score != ccw_score:
                    self.pack_dir = 1 if cw_score > ccw_score else -1
            if self.pack_dir == 0:
                self.pack_dir = 1 if (self.world.expedition_id % 2 == 1) else -1

        fighting_ready = sum(1 for m in active_mice if m.hp > 30)
        ahead_healthy_ready = 0
        ahead_killable = 0
        behind_healthy_ready = 0
        for e in ring_enemies:
            if e.immunityTurns > 0:
                continue
            d_pack = manhattan(e.pos, pack_center)
            if d_pack > 18:
                continue
            te = math.atan2(e.pos[1] - cy, e.pos[0] - cx)
            signed_dth = _wrap_angle(te - theta_pack) * self.pack_dir
            if e.hp <= 50 and signed_dth >= -0.02:
                ahead_killable += 1
            if e.hp > 50 and e.dashCooldown == 0:
                if signed_dth >= -0.01:
                    ahead_healthy_ready += 1
                else:
                    behind_healthy_ready += 1

        cooldown_ok = (state.turnNo - self.last_dir_flip_turn) >= 6
        forced_active_now = state.turnNo <= self.forced_march_until_turn
        early_wave_lock = exp_age < 6
        outnumbered_ahead = (
            (not early_wave_lock)
            and (not forced_active_now)
            and ahead_killable == 0
            and ahead_healthy_ready >= max(3, fighting_ready + 2)
            and behind_healthy_ready < ahead_healthy_ready
        )
        blocked_patrol = (
            ((not forced_active_now) or (self.forced_march_until_turn - state.turnNo) < 3)
            and self.pack_stall_turns >= 4
            and not ring_enemies
        )
        if cooldown_ok and (outnumbered_ahead or blocked_patrol):
            self.pack_dir = -self.pack_dir
            self.last_dir_flip_turn = state.turnNo
            self.pack_stall_turns = 0

        arc_offsets: dict[str, float] = {}
        for m in state.mice:
            tm = math.atan2(m.pos[1] - cy, m.pos[0] - cx)
            arc_offsets[m.id] = _wrap_angle(tm - theta_pack) * self.pack_dir * ring_r

        active_arcs = [arc_offsets[m.id] for m in active_mice]
        spread = (max(active_arcs) - min(active_arcs)) if active_arcs else 0.0
        return pack_center, spread, arc_offsets

    def _should_recall(
        self,
        state: PlayerResponse,
        turns_left: int,
        instant_kill_available: bool,
    ) -> bool:
        """Recall when <= 2 crippled mice (hp <= 30, cheese == 0), no kill chance, > 40 turns left, score <= 50."""
        if not state.mice or turns_left <= 40 or instant_kill_available:
            return False
        if self.estimated_score > 60 or self.estimated_score > 50:
            return False
        if len(state.mice) > 2:
            return False
        if any(m.hp > 30 or m.pocket.cheese > 0 for m in state.mice):
            return False
        if any(
            e.immunityTurns == 0
            and e.hp <= 30
            and any(manhattan(m.pos, e.pos) <= 12 for m in state.mice)
            for e in state.enemy
        ):
            return False
        if self._crippled_turns >= 2:
            return True
        return self.world.is_stagnating(state.mice[0].id)

    def _enemy_dash_threats_on_mouse(
        self,
        mouse: Mouse,
        enemies: list[EnemyMouse],
        dash_blocked_no_spawn: set[Coord],
    ) -> list[EnemyMouse]:
        """Return enemies with dashCooldown == 0, immunityTurns == 0 that can legally dash `mouse` this turn."""
        y_sign = self.world.y_up_sign
        walkable = self.world.walkable_cells
        threats: list[EnemyMouse] = []
        target_view = EnemyMouse(
            id=mouse.id,
            position=mouse.position,
            facing=mouse.facing,
            hp=mouse.hp,
            dashCooldown=mouse.dashCooldown,
            immunityTurns=mouse.immunityTurns,
            equipment=mouse.equipment,
            seenBy=[],
        )

        for e in enemies:
            # Enemies with immunityTurns > 0 CANNOT be targeted, but at dashCooldown == 0 can break immunity to hit us!
            if e.dashCooldown > 0:
                continue
            max_e_reach = (10 if e.equipment.boots > 0 else 8) + (3 if e.pocket.cheese >= 1 else 0)
            if manhattan(e.pos, mouse.pos) > max_e_reach + 1:
                continue
            efx, efy = dir_vec(e.facing, y_sign)
            stop_cell = (mouse.pos[0] - efx, mouse.pos[1] - efy)
            if stop_cell in dash_blocked_no_spawn or manhattan(e.pos, stop_cell) > max_e_reach:
                continue
            e_as_mouse = Mouse(
                id=e.id,
                position=e.position,
                facing=e.facing,
                hp=e.hp,
                speed=e.speed,
                dashCooldown=e.dashCooldown,
                immunityTurns=e.immunityTurns,
                pocket=e.pocket,
                equipment=e.equipment,
            )
            target_view.seenBy = [e.id]
            res = plan_legal_dash(
                mouse=e_as_mouse,
                enemy=target_view,
                known_cells=walkable,
                blocked_cells=dash_blocked_no_spawn,
                allow_boost=(e.pocket.cheese >= 1),
                y_up_sign=y_sign,
            )
            if res is not None:
                threats.append(e)
        return threats

    def _evaluate_defensive_save(
        self,
        mouse: Mouse,
        enemies: list[EnemyMouse],
        dash_blocked_no_spawn: set[Coord],
        threats: Optional[list[EnemyMouse]] = None,
    ) -> tuple[Optional[str], int, int, list[EnemyMouse]]:
        """Evaluate visible cd==0 dash threats and find a surviving Phase 3 facing turn.

        Returns (save_facing, cur_eff_dmg, best_eff_dmg, threats).
        Applies to EVERY non-volley mouse regardless of dashCooldown or cheese count.
        """
        if mouse.immunityTurns > 0:
            return None, 0, 0, []

        active_threats = (
            threats
            if threats is not None
            else self._enemy_dash_threats_on_mouse(mouse, enemies, dash_blocked_no_spawn)
        )
        if not active_threats:
            return None, 0, 0, []

        def _eff_damage(fac: str) -> int:
            dmgs = [_strike_damage_facings(e.facing, fac) for e in active_threats]
            if mouse.equipment.armor > 0:
                return sum(dmgs) - min(dmgs) if len(dmgs) > 1 else 0
            return sum(dmgs)

        cur_eff_dmg = _eff_damage(mouse.facing)
        severe = cur_eff_dmg >= mouse.hp or (mouse.hp <= 70 and cur_eff_dmg >= 50)
        if not severe:
            return None, cur_eff_dmg, cur_eff_dmg, active_threats

        primary_attacker = max(
            active_threats,
            key=lambda e: (_strike_damage_facings(e.facing, mouse.facing), -manhattan(e.pos, mouse.pos)),
        )
        toward_primary = _best_toward_dir(mouse.pos, primary_attacker.pos, self.world.y_up_sign)

        best_f: Optional[str] = None
        best_dmg = cur_eff_dmg
        for cand_f in ("up", "down", "left", "right"):
            if cand_f == mouse.facing:
                continue
            new_dmg = _eff_damage(cand_f)
            if new_dmg < best_dmg or (
                new_dmg == best_dmg and best_f is not None and cand_f == toward_primary
            ):
                best_dmg = new_dmg
                best_f = cand_f

        if best_f is not None and best_dmg < cur_eff_dmg and best_dmg < mouse.hp:
            return best_f, cur_eff_dmg, best_dmg, active_threats
        return None, cur_eff_dmg, best_dmg, active_threats

    def _check_defensive_facing_save(
        self,
        mouse: Mouse,
        enemies: list[EnemyMouse],
        dash_blocked_no_spawn: set[Coord],
    ) -> Optional[str]:
        """Return Phase 3 defensive facing turn if enemy dash threat is lethal or >= 50 on <= 70 HP."""
        save_f, _, _, _ = self._evaluate_defensive_save(mouse, enemies, dash_blocked_no_spawn)
        return save_f

    def _find_emergency_dodge_dash(
        self,
        mouse: Mouse,
        enemies: list[EnemyMouse],
        threats: list[EnemyMouse],
        dash_blocked_no_spawn: set[Coord],
        dash_blocked_with_spawn: set[Coord],
        stationary_phase4_cells: set[Coord],
        enemy_cells: set[Coord],
    ) -> Optional[tuple[EnemyMouse, list[Coord], bool, int, Coord]]:
        """Phase 4 escape dash into any legal visible enemy when turning cannot save life."""
        if mouse.dashCooldown > 0 or mouse.pos in self.world.ball_danger_cells:
            return None

        walkable = self.world.walkable_cells
        ball_danger = self.world.ball_danger_cells
        traps = self.world.known_traps
        tps = self.world.known_teleports
        y_sign = self.world.y_up_sign
        allow_boost = mouse.pocket.cheese >= 2
        m_blocked = (
            dash_blocked_with_spawn
            if mouse.id in self.world.left_spawn_mice
            else dash_blocked_no_spawn
        )
        threat_ids = {t.id for t in threats}

        best_rank: Optional[tuple] = None
        best_res: Optional[tuple[EnemyMouse, list[Coord], bool, int, Coord]] = None

        for enemy in enemies:
            if enemy.immunityTurns > 0 or mouse.id not in enemy.seenBy:
                continue
            max_reach = (mouse.boosted_dash_range if allow_boost else mouse.dash_range) + 1
            if abs(mouse.pos[0] - enemy.pos[0]) + abs(mouse.pos[1] - enemy.pos[1]) > max_reach:
                continue
            res = plan_legal_dash(
                mouse=mouse,
                enemy=enemy,
                known_cells=walkable,
                blocked_cells=m_blocked,
                allow_boost=allow_boost,
                y_up_sign=y_sign,
            )
            if res is None:
                continue
            dp, use_boost, dmg, stop_cell = res
            if stop_cell == mouse.pos:
                continue
            if (
                stop_cell in stationary_phase4_cells
                or stop_cell in enemy_cells
                or stop_cell in ball_danger
                or stop_cell in traps
                or stop_cell in tps
                or (
                    self.world.is_forbidden_labyrinth(stop_cell)
                    and not self.world.is_forbidden_labyrinth(mouse.pos)
                )
            ):
                continue

            other_threats = sum(
                1
                for oe in enemies
                if oe.id != enemy.id
                and oe.dashCooldown == 0
                and manhattan(oe.pos, stop_cell) <= (10 if oe.equipment.boots > 0 else 8) + (3 if oe.pocket.cheese > 0 else 0)
            )
            in_existing_threat_line = 1 if enemy.id in threat_ids else 0
            kills_target = 0 if (enemy.equipment.armor == 0 and dmg >= enemy.hp) else 1
            rank = (
                other_threats,
                kills_target,
                in_existing_threat_line,
                1 if use_boost else 0,
                -dmg,
                len(dp),
            )
            if best_rank is None or rank < best_rank:
                best_rank = rank
                best_res = (enemy, dp, use_boost, dmg, stop_cell)

        return best_res

    def _score_and_plan_focus_fire(
        self,
        state: PlayerResponse,
        ready_mice: list[Mouse],
        ring_enemies: list[EnemyMouse],
        pack_center: Coord,
        dash_blocked_no_spawn: set[Coord],
        dash_blocked_with_spawn: set[Coord],
        stationary_phase4_cells: set[Coord],
        enemy_cells: set[Coord],
        center: Optional[Coord],
        ring_r: Optional[float],
        forced_march_active: bool = False,
        minority_flee: bool = False,
        early_wave_lock: bool = False,
        convoy_mode: bool = False,
        protected_couriers: Optional[list[Mouse]] = None,
        convoy_restricted_courier_ids: Optional[set[str]] = None,
        brawl_enemy_ids: Optional[set[str]] = None,
    ) -> tuple[list[FocusTargetPlan], dict[str, DashCandidate]]:
        """Evaluate every visible enemy against current enemy.position and allocate synchronized Focus Fire."""
        self.primary_target_id = None
        self.secondary_target_id = None
        if not ring_enemies:
            return [], {}

        all_enemies = state.enemy
        walkable = self.world.walkable_cells
        ball_danger = self.world.ball_danger_cells
        traps = self.world.known_traps
        tps = self.world.known_teleports
        y_sign = self.world.y_up_sign
        n_pack_fighters = max(1, sum(1 for m in state.mice if m.hp > 30))
        n_alive_mice = len(state.mice)
        ready_id_set = {m.id for m in ready_mice}
        all_ally_pos_to_id = {m.pos: m.id for m in state.mice}
        non_ready_ally_cells = stationary_phase4_cells | {
            m.pos for m in state.mice if m.id not in ready_id_set
        }
        restricted_couriers = convoy_restricted_courier_ids or set()
        protected_c = protected_couriers or []
        brawl_ids = brawl_enemy_ids or set()
        theta_pack = (
            math.atan2(pack_center[1] - center[1], pack_center[0] - center[0])
            if (center is not None and ring_r is not None)
            else 0.0
        )

        # Precompute enemies that can dash in Phase 4 (including immunityTurns > 0 at cd == 0!)
        ready_threat_enemies = [
            oe
            for oe in all_enemies
            if oe.dashCooldown == 0 and oe.hp > 30
        ]
        cd1_threat_enemies = [
            oe
            for oe in all_enemies
            if oe.dashCooldown <= 1
        ]

        candidates: list[FocusTargetPlan] = []
        for enemy in ring_enemies:
            if enemy.immunityTurns > 2:
                continue
            if minority_flee and (enemy.hp > 20 or enemy.equipment.armor > 0 or enemy.immunityTurns > 0):
                continue
            if (forced_march_active or early_wave_lock) and center is not None and ring_r is not None:
                te = math.atan2(enemy.pos[1] - center[1], enemy.pos[0] - center[0])
                arc_from_pack = _wrap_angle(te - theta_pack) * (self.pack_dir if self.pack_dir != 0 else 1) * ring_r
                min_m_dist = min(manhattan(m.pos, enemy.pos) for m in state.mice)
                if early_wave_lock and arc_from_pack < -3.0 and manhattan(enemy.pos, pack_center) > 10 and min_m_dist > 10:
                    continue
                if forced_march_active and arc_from_pack < -4.0 and manhattan(enemy.pos, pack_center) > 8:
                    continue

            pred_pos = self._predict_enemy_pos_phase7(enemy)
            nearby_allies = 0
            nearby_ready = 0
            third_party_by_team: dict[str, int] = {}

            for oe in all_enemies:
                if oe.id == enemy.id:
                    continue
                d = manhattan(oe.pos, enemy.pos)
                if d <= 10:
                    same_team = (not enemy.teamId) or (oe.teamId == enemy.teamId)
                    if same_team:
                        nearby_allies += 1
                        if oe.dashCooldown == 0 and oe.hp > 30:
                            nearby_ready += 1
                    else:
                        if oe.dashCooldown == 0:
                            third_party_by_team[oe.teamId] = third_party_by_team.get(oe.teamId, 0) + 1
                            nearby_ready += 1

            third_party_ready = sum(third_party_by_team.values())
            third_party_max_dmg = (
                min(150, max(third_party_by_team.values()) * 50)
                if third_party_by_team
                else 0
            )
            if enemy.equipment.armor > 0 and third_party_max_dmg > 0:
                third_party_max_dmg = max(0, third_party_max_dmg - 50)

            in_brawl = (enemy.id in brawl_ids) or (third_party_ready > 0)
            e_threat_reach = (10 if enemy.equipment.boots > 0 else 8) + (3 if enemy.pocket.cheese > 0 else 0)
            threatened_couriers = (
                [
                    c
                    for c in protected_c
                    if manhattan(enemy.pos, c.pos) <= e_threat_reach
                    and (c.immunityTurns == 0 or (c.immunityTurns == 1 and enemy.dashCooldown <= 1))
                ]
                if convoy_mode
                else []
            )
            threatens_courier = bool(threatened_couriers)
            is_piracy_target = convoy_mode and enemy.immunityTurns == 0 and enemy.pocket.coins >= 3

            dash_cands: list[DashCandidate] = []
            if enemy.immunityTurns == 0 and ready_mice and not self.world.is_forbidden_labyrinth(enemy.pos):
                epos = enemy.pos
                for m in ready_mice:
                    if m.id not in enemy.seenBy:
                        continue
                    is_restricted_courier = convoy_mode and m.id in restricted_couriers
                    # In Convoy mode, couriers with >=2 coins NEVER dive into brawls
                    if is_restricted_courier and in_brawl:
                        continue
                    # Reserve last 1 cheese always for emergency heal: 1 (boost only if cheese >= 2); couriers never boost for attack
                    allow_boost = False if is_restricted_courier else (m.pocket.cheese >= 2)
                    max_reach = (m.boosted_dash_range if allow_boost else m.dash_range) + 1
                    if abs(m.pos[0] - epos[0]) + abs(m.pos[1] - epos[1]) > max_reach:
                        continue

                    dmg_est = _strike_damage_facings(m.facing, enemy.facing)
                    if is_restricted_courier and (enemy.equipment.armor > 0 or dmg_est < enemy.hp):
                        continue
                    if m.hp <= 30 and m.equipment.armor == 0:
                        one_shot = enemy.equipment.armor == 0 and dmg_est >= enemy.hp
                        if not one_shot or (n_alive_mice <= 2 and enemy.dashCooldown == 0 and enemy.hp > 20):
                            continue

                    m_blocked = (
                        dash_blocked_with_spawn
                        if m.id in self.world.left_spawn_mice
                        else dash_blocked_no_spawn
                    )
                    res = plan_legal_dash(
                        mouse=m,
                        enemy=enemy,
                        known_cells=walkable,
                        blocked_cells=m_blocked,
                        allow_boost=allow_boost,
                        y_up_sign=y_sign,
                    )
                    if res is None:
                        continue
                    dp, use_boost, dmg, stop_cell = res

                    # Phase 4 invariant: stationary ally/enemy at stop_cell wins collision & cancels our strike!
                    if (
                        stop_cell in non_ready_ally_cells
                        or stop_cell in enemy_cells
                        or stop_cell in ball_danger
                        or stop_cell in traps
                        or stop_cell in tps
                        or (
                            self.world.is_forbidden_labyrinth(stop_cell)
                            and not self.world.is_forbidden_labyrinth(m.pos)
                        )
                    ):
                        continue

                    if is_restricted_courier:
                        # Rule 2 for COURIER (coins>=2): only 100% safe kill strictly on the way toward EXIT with zero other cd<=1 threats nearby
                        if enemy.equipment.armor > 0 or dmg < enemy.hp or use_boost:
                            continue
                        if center is None:
                            continue
                        cur_ed = manhattan(m.pos, center)
                        if (
                            manhattan(stop_cell, center) >= cur_ed
                            or manhattan(enemy.pos, center) > cur_ed
                            or len(dp) > m.speed + 2
                        ):
                            continue
                        other_cd1 = any(
                            oe.id != enemy.id
                            and (
                                manhattan(oe.pos, m.pos)
                                <= (10 if oe.equipment.boots > 0 else 8) + (3 if oe.pocket.cheese > 0 else 0) + 1
                                or manhattan(oe.pos, stop_cell)
                                <= (10 if oe.equipment.boots > 0 else 8) + (3 if oe.pocket.cheese > 0 else 0) + 1
                            )
                            for oe in cd1_threat_enemies
                        )
                        if other_cd1:
                            continue

                    threats_at_stop = sum(
                        1
                        for oe in ready_threat_enemies
                        if oe.id != enemy.id
                        and abs(oe.pos[0] - stop_cell[0]) + abs(oe.pos[1] - stop_cell[1])
                        <= (10 if oe.equipment.boots > 0 else 8) + (3 if oe.pocket.cheese > 0 else 0)
                    )
                    healthy_bonus = 20.0 if m.hp > 50 else 0.0
                    cand_score = (
                        dmg * 2.2
                        + healthy_bonus
                        - len(dp) * 1.5
                        - (12.0 if use_boost else 0.0)
                        - threats_at_stop * 8.0
                    )
                    slot_name = classify_side_slot(m.facing, enemy.facing, y_sign)
                    dash_cands.append(
                        DashCandidate(
                            mouse=m,
                            enemy=enemy,
                            path=dp,
                            stop_cell=stop_cell,
                            damage=dmg,
                            use_boost=use_boost,
                            pre_cell_score=cand_score,
                            side_slot=slot_name,
                        )
                    )

            # Group best candidate per unique side slot (back/side_1/side_2/front) -> 0 stop_cell collisions
            slot_winners: dict[str, DashCandidate] = {}
            for dc in dash_cands:
                cur_slot = slot_winners.get(dc.side_slot)
                occ_dc = all_ally_pos_to_id.get(dc.stop_cell)
                occ_pen = 1 if (occ_dc is not None and occ_dc != dc.mouse.id) else 0
                key_dc = (
                    occ_pen,
                    1 if dc.use_boost else 0,
                    0 if dc.mouse.hp > 45 else 1,
                    len(dc.path),
                    -dc.mouse.hp,
                    -dc.pre_cell_score,
                )
                if cur_slot is None:
                    slot_winners[dc.side_slot] = dc
                else:
                    occ_cur = all_ally_pos_to_id.get(cur_slot.stop_cell)
                    cur_occ_pen = 1 if (occ_cur is not None and occ_cur != cur_slot.mouse.id) else 0
                    key_cur = (
                        cur_occ_pen,
                        1 if cur_slot.use_boost else 0,
                        0 if cur_slot.mouse.hp > 45 else 1,
                        len(cur_slot.path),
                        -cur_slot.mouse.hp,
                        -cur_slot.pre_cell_score,
                    )
                    if key_dc < key_cur:
                        slot_winners[dc.side_slot] = dc
            unique_dashers = sorted(slot_winners.values(), key=lambda dc: dc.pre_cell_score, reverse=True)
            all_dashers_sorted = sorted(dash_cands, key=lambda dc: dc.pre_cell_score, reverse=True)

            # Pessimistic armor absorption: armor breaks on 1 strike (worst-case strongest hit absorbed)
            sorted_asc = sorted(dc.damage for dc in unique_dashers)
            if enemy.equipment.armor > 0:
                effective_dmgs = sorted_asc[:-1] if len(sorted_asc) > 1 else []
            else:
                effective_dmgs = sorted_asc
            total_dmg = sum(effective_dmgs)
            guaranteed_kill = enemy.immunityTurns == 0 and total_dmg >= enemy.hp

            dist_pack = manhattan(enemy.pos, pack_center)
            if enemy.immunityTurns in (1, 2):
                score = (
                    80.0
                    - dist_pack * 3.5
                    - (enemy.immunityTurns - 1) * 25.0
                    + (40.0 if enemy.hp <= 50 else 0.0)
                )
                if threatens_courier:
                    score += 360.0 + max(c.pocket.coins for c in threatened_couriers) * 25.0
            else:
                score = 200.0 - dist_pack * 5.0
                if guaranteed_kill:
                    score += 700.0
                    if third_party_ready == 0:
                        score += 85.0
                    elif total_dmg > third_party_max_dmg:
                        score += 40.0
                    else:
                        score -= 60.0
                elif len(unique_dashers) >= 2 and total_dmg >= max(60, enemy.hp - 20):
                    score += 240.0
                if threatens_courier:
                    max_c_coins = max(c.pocket.coins for c in threatened_couriers)
                    cd_mult = 1.0 if enemy.dashCooldown == 0 else (0.75 if enemy.dashCooldown == 1 else 0.45)
                    score += (760.0 + max_c_coins * 45.0) * cd_mult if guaranteed_kill else (420.0 + max_c_coins * 25.0) * cd_mult
                if is_piracy_target:
                    if guaranteed_kill:
                        score += 620.0 + enemy.pocket.coins * 55.0
                    else:
                        score += 240.0 + enemy.pocket.coins * 40.0
                if in_brawl and not guaranteed_kill:
                    score -= 180.0
                if enemy.hp <= 25:
                    score += 420.0
                elif enemy.hp <= 50:
                    score += 300.0
                elif enemy.hp <= 75:
                    score += 95.0
                if enemy.dashCooldown > 0:
                    score += 240.0 + min(enemy.dashCooldown, 4) * 20.0
                elif enemy.immunityTurns == 0 and self.world.enemy_afk_turns.get(enemy.id, 0) == 0:
                    score -= 80.0
                if nearby_allies == 0:
                    score += 75.0
                elif nearby_allies == 1:
                    score += 25.0
                else:
                    score -= 45.0 * (nearby_allies - 1)
                if enemy.equipment.armor > 0 and len(unique_dashers) < 2:
                    score -= 110.0
                if center is not None and ring_r is not None:
                    er = math.hypot(enemy.pos[0] - center[0], enemy.pos[1] - center[1])
                    if er >= ring_r - 8.0:
                        score += 35.0
                    else:
                        score -= (ring_r - 8.0 - er) * 4.0

            candidates.append(
                FocusTargetPlan(
                    enemy=enemy,
                    predicted_pos=pred_pos,
                    score=score,
                    dashers=all_dashers_sorted,
                    total_post_armor_dmg=total_dmg,
                    guaranteed_kill=guaranteed_kill,
                    nearby_enemy_allies=nearby_allies,
                    nearby_ready_enemies=nearby_ready,
                    third_party_ready=third_party_ready,
                    third_party_max_dmg=third_party_max_dmg,
                    threatens_courier=threatens_courier,
                    is_piracy_target=is_piracy_target,
                    in_brawl=in_brawl,
                )
            )

        candidates.sort(key=lambda p: p.score, reverse=True)
        if not candidates:
            return [], {}

        self.primary_target_id = candidates[0].enemy.id
        if len(candidates) >= 2:
            self.secondary_target_id = candidates[1].enemy.id

        assigned_dashes: dict[str, DashCandidate] = {}
        reserved_stop_cells: set[Coord] = set()
        used_boost_count = 0

        for plan in candidates:
            enemy = plan.enemy
            if enemy.immunityTurns > 0 or not plan.dashers:
                continue

            other_targets_reachable = {
                dc.mouse.id: sum(
                    1
                    for p2 in candidates
                    if p2.enemy.id != enemy.id
                    and p2.enemy.immunityTurns == 0
                    and any(d2.mouse.id == dc.mouse.id for d2 in p2.dashers)
                )
                for dc in plan.dashers
            }
            chosen_for_target = assign_surround_volley(
                enemy=enemy,
                dash_candidates=plan.dashers,
                reserved_stop_cells=reserved_stop_cells,
                assigned_mouse_ids=set(assigned_dashes),
                ready_threat_enemies=ready_threat_enemies,
                other_targets_count=other_targets_reachable,
                third_party_ready=plan.third_party_ready,
                third_party_max_dmg=plan.third_party_max_dmg,
                nearby_ready_enemies=plan.nearby_ready_enemies,
                n_pack_fighters=n_pack_fighters,
                used_boost_count=used_boost_count,
                max_boosts_per_turn=2,
                ready_pos_to_id=all_ally_pos_to_id,
                n_alive_mice=n_alive_mice,
                minority_flee=minority_flee,
                enemy_cells=enemy_cells,
                brawl_free_only=plan.in_brawl,
            )
            for dc in chosen_for_target:
                assigned_dashes[dc.mouse.id] = dc
                reserved_stop_cells.add(dc.stop_cell)
                if dc.use_boost:
                    used_boost_count += 1

        # Fixpoint invariant: no assigned dash may stop on a cell still occupied by a non-dashing ally
        all_ally_pos_to_id = {m.pos: m.id for m in state.mice}
        while assigned_dashes:
            changed = False
            for mid in list(assigned_dashes):
                dc = assigned_dashes[mid]
                occ_id = all_ally_pos_to_id.get(dc.stop_cell)
                if occ_id is not None and occ_id != mid and occ_id not in assigned_dashes:
                    del assigned_dashes[mid]
                    changed = True
            # Re-check lethality per target after any removal so no non-lethal fragment remains
            by_enemy: dict[str, list[DashCandidate]] = {}
            for dc in assigned_dashes.values():
                by_enemy.setdefault(dc.enemy.id, []).append(dc)
            for eid, dcs in by_enemy.items():
                target_e = dcs[0].enemy
                has_arm = target_e.equipment.armor > 0
                tot = sum(x.damage for x in dcs)
                p_dmg = tot - max(x.damage for x in dcs) if has_arm else tot
                o_dmg = tot - min(x.damage for x in dcs) if has_arm else tot
                valid = (
                    (o_dmg >= target_e.hp and (p_dmg >= target_e.hp or len(dcs) >= 3))
                    if has_arm
                    else (p_dmg >= target_e.hp)
                )
                if not valid:
                    for x in dcs:
                        assigned_dashes.pop(x.mouse.id, None)
                    changed = True
            if not changed:
                break

        return candidates, assigned_dashes

    def decide(
        self, state: PlayerResponse, turns_remaining_hint: Optional[int] = None
    ) -> CommandPlayer:
        t_start = time.monotonic()
        budget_sec = 0.28
        if state.nextTurnIn > 0.25:
            budget_sec = min(0.42, max(0.18, state.nextTurnIn * 0.35))
        deadline = t_start + budget_sec

        prev_alive_before = self._prev_alive_count
        if state.roundId != self.world.round_id:
            self._reset_round_strategy()
        self.world.update(state)

        if self.world.wave_respawned_this_turn or (prev_alive_before == 0 and len(state.mice) > 0):
            self._reset_wave_strategy()

        self._update_score_estimate(state)

        if not state.mice:
            return CommandPlayer(roundId=state.roundId, turnNo=state.turnNo, mice=[])

        self.wave_initial_count = max(self.wave_initial_count, len(state.mice))

        turns_left = (
            turns_remaining_hint
            if turns_remaining_hint is not None
            else max(0, self.total_turns - state.turnNo)
        )
        if self.strategy_mode == "convoy":
            return self._decide_convoy(state, turns_left, deadline)
        center = self.world.estimated_center
        ring_r = self.world.outer_ring_radius
        next_turn = state.turnNo + 1

        self._blind_exit_mice.clear()
        ring_enemies = [
            e for e in state.enemy if self._is_enemy_in_ring_zone(e, center, ring_r)
        ]
        pack_center, pack_spread, arc_offsets = self._update_pack_direction_and_cohesion(
            state, ring_enemies, center, ring_r
        )
        forced_march_active = state.turnNo <= self.forced_march_until_turn
        early_wave_lock = self.world.expedition_age(state.turnNo) < 6
        enemies_within_14 = [
            e
            for e in state.enemy
            if manhattan(pack_center, e.pos) <= 14
            or any(manhattan(m.pos, e.pos) <= 14 for m in state.mice)
        ]
        minority_flee = len(state.mice) <= 2 and len(enemies_within_14) >= 3
        if minority_flee and center is not None and enemies_within_14:
            cx, cy = center
            th_pack = math.atan2(pack_center[1] - cy, pack_center[0] - cx)
            ahead_sum = sum(
                _wrap_angle(math.atan2(e.pos[1] - cy, e.pos[0] - cx) - th_pack)
                for e in enemies_within_14
            )
            if abs(ahead_sum) > 1e-4:
                self.pack_dir = -1 if ahead_sum > 0 else 1
                arc_offsets = {
                    m.id: _wrap_angle(math.atan2(m.pos[1] - cy, m.pos[0] - cx) - th_pack)
                    * self.pack_dir
                    * (ring_r or 1.0)
                    for m in state.mice
                }

        # Shared static blocked sets (computed ONCE per turn to avoid copying thousands of wall coords)
        sample_mouse = state.mice[0]
        dash_blocked_no_spawn = self.world.blocked_for_mouse(
            sample_mouse, next_turn, include_balls=True, left_spawn=False
        )
        dash_blocked_with_spawn = (
            dash_blocked_no_spawn
            | self.world.spawn_cells
            | self.world.current_wave_spawn_cells
        )

        enemy_cells: set[Coord] = {e.pos for e in state.enemy}
        stationary_enemy_cells: set[Coord] = {
            e.pos
            for e in state.enemy
            if not e.walked or self.world.enemy_afk_turns.get(e.id, 0) >= 1
        }

        commands: dict[str, CommandMouse] = {}
        planned_paths: dict[str, list[Coord]] = {}
        stationary_ally_cells: set[Coord] = set()
        reserved_end_cells: set[Coord] = set(enemy_cells)
        reserved_steps: set[tuple[int, Coord]] = set()
        claimed_loot: set[Coord] = set()

        # Phase 3 Step A: Prioritize survival heals BEFORE allocating Phase 4 dashes so healers reserve their tile
        saved_eval_cache: dict[str, tuple[Optional[str], int, int, list[EnemyMouse]]] = {}
        for mouse in state.mice:
            if mouse.pocket.cheese <= 0 or mouse.hp >= 100:
                continue
            in_ball_danger = mouse.pos in self.world.ball_danger_cells
            ready_threat_near = any(
                e.dashCooldown == 0
                and e.immunityTurns == 0
                and manhattan(mouse.pos, e.pos) <= 12
                for e in state.enemy
            )
            wants_heal = (
                (mouse.hp <= 50 and ready_threat_near)
                or (not in_ball_danger and mouse.hp <= 45)
                or (not in_ball_danger and mouse.hp <= 60 and mouse.pocket.cheese >= 2 and ready_threat_near)
            )
            if wants_heal:
                if ready_threat_near and not in_ball_danger:
                    ev = self._evaluate_defensive_save(mouse, state.enemy, dash_blocked_no_spawn)
                    saved_eval_cache[mouse.id] = ev
                    save_f, cur_eff_dmg, best_eff_dmg, threats = ev
                    if threats and min(100, mouse.hp + 50) <= cur_eff_dmg and (
                        save_f is not None or mouse.dashCooldown == 0
                    ):
                        # Heal alone is still fatal in Phase 4 -> let Step B turn or dodge-dash!
                        continue
                self.mouse_states[mouse.id] = MouseRole.SUPPORT_BACKLINE
                commands[mouse.id] = CommandMouse(id=mouse.id, heal=1)
                stationary_ally_cells.add(mouse.pos)
                reserved_end_cells.add(mouse.pos)
                for step_idx in range(1, 8):
                    reserved_steps.add((step_idx, mouse.pos))

        # Phase 4-5: Synchronized Focus Fire dashes (strictly against current enemy.position!)
        ready_mice = [
            m
            for m in state.mice
            if m.id not in commands
            and m.dashCooldown == 0
            and m.pos not in self.world.ball_danger_cells
        ]
        focus_plans, assigned_dashes = self._score_and_plan_focus_fire(
            state=state,
            ready_mice=ready_mice,
            ring_enemies=ring_enemies,
            pack_center=pack_center,
            dash_blocked_no_spawn=dash_blocked_no_spawn,
            dash_blocked_with_spawn=dash_blocked_with_spawn,
            stationary_phase4_cells=stationary_ally_cells,
            enemy_cells=enemy_cells,
            center=center,
            ring_r=ring_r,
            forced_march_active=forced_march_active,
            minority_flee=minority_flee,
            early_wave_lock=early_wave_lock,
        )
        instant_kill_available = any(p.guaranteed_kill for p in focus_plans)

        # Smart anti-wipe recall check (rare: only crippled solo mouse far from fights)
        if self._should_recall(state, turns_left, instant_kill_available):
            self._prev_lethal_dashes.clear()
            return CommandPlayer(roundId=state.roundId, turnNo=state.turnNo, mice=[], recall=True)

        # Assign dash commands & reserve their stop_cells
        assigned_dmgs: dict[str, list[int]] = {}
        enemy_by_id = {e.id: e for e in state.enemy}
        for mid, dc in assigned_dashes.items():
            self.mouse_states[mid] = MouseRole.HUNTER
            commands[mid] = CommandMouse(
                id=mid,
                target=dc.enemy.id,
                path=[[p[0], p[1]] for p in dc.path],
                boost=True if dc.use_boost else None,
            )
            assigned_dmgs.setdefault(dc.enemy.id, []).append(dc.damage)
            stop_c = dc.stop_cell
            stationary_ally_cells.add(stop_c)
            reserved_end_cells.add(stop_c)
            for step_idx in range(1, 8):
                cell = dc.path[step_idx - 1] if step_idx - 1 < len(dc.path) else stop_c
                reserved_steps.add((step_idx, cell))

        doomed_enemy_ids: set[str] = set()
        for p in focus_plans:
            dmgs = assigned_dmgs.get(p.enemy.id, ())
            if dmgs:
                post = (sum(dmgs) - max(dmgs)) if p.enemy.equipment.armor > 0 else sum(dmgs)
            else:
                post = 0
            if post > 0:
                self._record_dash_outcome(p.enemy, post)
            if post >= p.enemy.hp:
                doomed_enemy_ids.add(p.enemy.id)
        live_focus_plans = [p for p in focus_plans if p.enemy.id not in doomed_enemy_ids]

        # Phase 3 Step B & Rescue Priority: for every mouse NOT in a lethal volley, evaluate cd==0 dash threats:
        # 1) heal: 1 if hp <= 50 and cheese >= 1; 2) surviving facing turn; 3) emergency dodge dash if cd == 0.
        non_volley_positions = {m.pos for m in state.mice if m.id not in commands}
        remaining_mice: list[Mouse] = []
        for mouse in state.mice:
            if mouse.id in commands:
                continue
            save_facing, cur_eff_dmg, best_eff_dmg, threats = (
                saved_eval_cache[mouse.id]
                if mouse.id in saved_eval_cache
                else self._evaluate_defensive_save(mouse, state.enemy, dash_blocked_no_spawn)
            )
            severe_threat = bool(threats) and (
                cur_eff_dmg >= mouse.hp or (mouse.hp <= 70 and cur_eff_dmg >= 50)
            )
            heal_survives = mouse.pocket.cheese >= 1 and min(100, mouse.hp + 50) > cur_eff_dmg
            if severe_threat and mouse.hp <= 50 and heal_survives and mouse.pos not in self.world.ball_danger_cells:
                self.mouse_states[mouse.id] = MouseRole.SUPPORT_BACKLINE
                commands[mouse.id] = CommandMouse(id=mouse.id, heal=1)
                stationary_ally_cells.add(mouse.pos)
                reserved_end_cells.add(mouse.pos)
                for step_idx in range(1, 8):
                    reserved_steps.add((step_idx, mouse.pos))
                continue
            if save_facing is not None:
                self.mouse_states[mouse.id] = MouseRole.SUPPORT_BACKLINE
                commands[mouse.id] = CommandMouse(id=mouse.id, facing=save_facing)
                stationary_ally_cells.add(mouse.pos)
                reserved_end_cells.add(mouse.pos)
                for step_idx in range(1, 8):
                    reserved_steps.add((step_idx, mouse.pos))
                continue
            if threats and best_eff_dmg >= mouse.hp and mouse.dashCooldown == 0:
                dodge_occupied = stationary_ally_cells | (non_volley_positions - {mouse.pos})
                dodge_res = self._find_emergency_dodge_dash(
                    mouse=mouse,
                    enemies=state.enemy,
                    threats=threats,
                    dash_blocked_no_spawn=dash_blocked_no_spawn,
                    dash_blocked_with_spawn=dash_blocked_with_spawn,
                    stationary_phase4_cells=dodge_occupied,
                    enemy_cells=enemy_cells,
                )
                if dodge_res is not None:
                    d_enemy, dp, use_boost, dmg, stop_c = dodge_res
                    self.mouse_states[mouse.id] = MouseRole.SUPPORT_BACKLINE
                    commands[mouse.id] = CommandMouse(
                        id=mouse.id,
                        target=d_enemy.id,
                        path=[[p[0], p[1]] for p in dp],
                        boost=True if use_boost else None,
                    )
                    non_volley_positions.discard(mouse.pos)
                    stationary_ally_cells.add(stop_c)
                    reserved_end_cells.add(stop_c)
                    for step_idx in range(1, 8):
                        cell = dp[step_idx - 1] if step_idx - 1 < len(dp) else stop_c
                        reserved_steps.add((step_idx, cell))
                    if d_enemy.equipment.armor == 0 and dmg >= d_enemy.hp:
                        self._record_dash_outcome(d_enemy, dmg)
                    continue
            if severe_threat and mouse.hp <= 50 and mouse.pocket.cheese >= 1 and mouse.pos not in self.world.ball_danger_cells:
                self.mouse_states[mouse.id] = MouseRole.SUPPORT_BACKLINE
                commands[mouse.id] = CommandMouse(id=mouse.id, heal=1)
                stationary_ally_cells.add(mouse.pos)
                reserved_end_cells.add(mouse.pos)
                for step_idx in range(1, 8):
                    reserved_steps.add((step_idx, mouse.pos))
                continue
            remaining_mice.append(mouse)

        # Compute Compass Formation lane assignments & ENCIRCLE pincer assignments once per turn
        compass_lanes = self._compute_compass_lanes(state.mice, center, ring_r)
        encircle_assignments = (
            {}
            if minority_flee
            else self._assign_encircle_slots(
                remaining_mice=remaining_mice,
                live_focus_plans=live_focus_plans,
                blocked_static=dash_blocked_no_spawn,
                center=center,
                ring_r=ring_r,
            )
        )

        # Sort moving wolves vanguard-first (or spawn-exit front-row first closest to center when inside a cramped spawn box < 25 cells)
        blind_sort = bool(self.world.walls) and any(
            m.id not in self.world.left_spawn_mice
            and sum(1 for dx in range(-4, 5) for dy in range(-4, 5) if abs(dx) + abs(dy) <= 4 and (m.pos[0] + dx, m.pos[1] + dy) in self.world.walkable_cells) < 25
            for m in remaining_mice
        )
        remaining_mice.sort(
            key=lambda m: (
                0 if (blind_sort and m.id not in self.world.left_spawn_mice)
                else (0 if self._mouse_on_ring_corridor(m, center, ring_r) else 1),
                manhattan(m.pos, center) if (blind_sort and m.id not in self.world.left_spawn_mice and center is not None) else 0,
                -arc_offsets.get(m.id, 0.0),
                -m.hp,
                -m.speed,
            )
        )
        phase7_order = {m.id: idx for idx, m in enumerate(remaining_mice)}

        # Track how many flankers converge on each live enemy so large 10-mouse squads split onto 2nd target
        flanker_counts: dict[str, int] = {}

        has_left_spawn = any(m.id in self.world.left_spawn_mice for m in remaining_mice)
        pass2_no_spawn = (
            dash_blocked_no_spawn | stationary_enemy_cells
            if stationary_enemy_cells
            else dash_blocked_no_spawn
        )
        pass2_with_spawn = (
            (pass2_no_spawn | self.world.spawn_cells | self.world.current_wave_spawn_cells)
            if has_left_spawn
            else None
        )

        # Phase 7: Backstab Setup / Flank Intercept / Wounded Kite / Pack Perimeter Patrol
        for mouse in remaining_mice:
            base_ref = (
                pass2_with_spawn
                if (pass2_with_spawn is not None and mouse.id in self.world.left_spawn_mice)
                else pass2_no_spawn
            )
            if stationary_ally_cells or mouse.pos in base_ref:
                mouse_blocked = base_ref | stationary_ally_cells
                mouse_blocked.discard(mouse.pos)
            else:
                mouse_blocked = base_ref

            if time.monotonic() > deadline:
                cmd, path = self._anytime_fallback(
                    mouse, mouse_blocked, reserved_end_cells, reserved_steps, state.enemy
                )
                commands[mouse.id] = cmd
                if path:
                    self._reserve_mouse_path(
                        mouse.id, path, planned_paths, reserved_end_cells, reserved_steps
                    )
                else:
                    stationary_ally_cells.add(mouse.pos)
                    reserved_end_cells.add(mouse.pos)
                continue

            turn_dir: Optional[str] = None
            if self.world.collision_streak.get(mouse.id, 0) >= 2:
                path = self._break_collision_deadlock(
                    mouse, mouse_blocked, reserved_end_cells, reserved_steps, state.enemy, pack_center
                )
            else:
                path, turn_dir = self._plan_wolf_movement(
                    mouse=mouse,
                    state=state,
                    blocked=mouse_blocked,
                    focus_plans=live_focus_plans,
                    encircle_assign=encircle_assignments.get(mouse.id),
                    compass_lane=compass_lanes.get(mouse.id, "CENTER"),
                    flanker_counts=flanker_counts,
                    ring_enemies=ring_enemies,
                    doomed_enemy_ids=doomed_enemy_ids,
                    forced_march_active=forced_march_active,
                    minority_flee=minority_flee,
                    pack_center=pack_center,
                    pack_spread=pack_spread,
                    arc_offset=arc_offsets.get(mouse.id, 0.0),
                    claimed_loot=claimed_loot,
                    reserved_end_cells=reserved_end_cells,
                    reserved_steps=reserved_steps,
                    center=center,
                    ring_r=ring_r,
                )

            if turn_dir is not None and not path:
                if mouse.pos not in self.world.ball_danger_cells:
                    if turn_dir != mouse.facing:
                        commands[mouse.id] = CommandMouse(id=mouse.id, facing=turn_dir)
                        stationary_ally_cells.add(mouse.pos)
                        reserved_end_cells.add(mouse.pos)
                        for step_idx in range(1, 8):
                            reserved_steps.add((step_idx, mouse.pos))
                        continue
                    elif mouse.pos not in reserved_end_cells:
                        commands[mouse.id] = CommandMouse(id=mouse.id)
                        stationary_ally_cells.add(mouse.pos)
                        reserved_end_cells.add(mouse.pos)
                        for step_idx in range(1, 8):
                            reserved_steps.add((step_idx, mouse.pos))
                        continue

            path = self._enforce_fog_and_ring_safety(
                mouse,
                path,
                mouse_blocked,
                reserved_end_cells,
                allow_deep_fog=(mouse.id in self._blind_exit_mice),
            )

            if not path:
                path = self._best_safe_step(
                    mouse,
                    mouse_blocked,
                    reserved_end_cells,
                    reserved_steps=reserved_steps,
                    prefer_toward=pack_center,
                    enemies=state.enemy,
                    allow_unknown=False,
                )
            if not path:
                path = self._best_safe_step(
                    mouse,
                    mouse_blocked,
                    reserved_end_cells,
                    reserved_steps=reserved_steps,
                    prefer_toward=pack_center,
                    enemies=state.enemy,
                    allow_unknown=True,
                )
            if not path:
                hard_blocked = set(dash_blocked_no_spawn) | stationary_ally_cells | enemy_cells
                if mouse.id in self.world.left_spawn_mice:
                    hard_blocked |= self.world.spawn_cells | self.world.current_wave_spawn_cells
                hard_blocked.discard(mouse.pos)
                path = self._best_safe_step(
                    mouse,
                    hard_blocked,
                    set(),
                    reserved_steps=set(),
                    prefer_toward=pack_center,
                    enemies=state.enemy,
                    allow_unknown=True,
                )

            if path:
                self._reserve_mouse_path(
                    mouse.id, path, planned_paths, reserved_end_cells, reserved_steps
                )
                commands[mouse.id] = CommandMouse(
                    id=mouse.id,
                    path=[[p[0], p[1]] for p in path],
                )
            else:
                peek_dir = self._pick_combat_or_peek_facing(mouse, ring_enemies, mouse_blocked)
                if (
                    peek_dir
                    and peek_dir != mouse.facing
                    and mouse.pos not in self.world.ball_danger_cells
                ):
                    commands[mouse.id] = CommandMouse(id=mouse.id, facing=peek_dir)
                else:
                    commands[mouse.id] = CommandMouse(id=mouse.id)
                stationary_ally_cells.add(mouse.pos)
                reserved_end_cells.add(mouse.pos)

        self.world.record_sent_commands(planned_paths, state.turnNo)

        # Put lower-damage armor-breakers first; preserve Phase-7 order for non-dashers & vacating order for dashers
        def _cmd_order_key(m: Mouse) -> tuple[int, int, str]:
            dc = assigned_dashes.get(m.id)
            if dc is not None and dc.enemy.equipment.armor > 0:
                return (0, dc.damage, m.id)
            return (1, phase7_order.get(m.id, 999), m.id)

        ordered_mice = sorted(
            (m for m in state.mice if m.id in commands),
            key=_cmd_order_key,
        )
        pos_to_mid = {m.pos: m.id for m in ordered_mice if commands[m.id].target is not None}
        for _ in range(len(ordered_mice)):
            moved_swap = False
            idx_map = {m.id: i for i, m in enumerate(ordered_mice)}
            for mid, cmd_m in commands.items():
                if cmd_m.target is not None and cmd_m.path and len(cmd_m.path) >= 2:
                    stop_c = (cmd_m.path[-2][0], cmd_m.path[-2][1])
                    dep_id = pos_to_mid.get(stop_c)
                    if dep_id is not None and dep_id != mid and idx_map[dep_id] > idx_map[mid]:
                        i_a, i_b = idx_map[mid], idx_map[dep_id]
                        dc_a = assigned_dashes.get(mid)
                        if dc_a is None or dc_a.enemy.equipment.armor == 0:
                            ordered_mice[i_a], ordered_mice[i_b] = ordered_mice[i_b], ordered_mice[i_a]
                            moved_swap = True
                            break
            if not moved_swap:
                break
        return CommandPlayer(
            roundId=state.roundId,
            turnNo=state.turnNo,
            mice=[commands[m.id] for m in ordered_mice],
        )

    def _assign_convoy_roles(
        self, mice: list[Mouse], exit_pt: Coord
    ) -> dict[str, str]:
        """Dynamically assign COURIER (2-3), SAPPER (1-2), ESCORT (rest) scaled to squad size."""
        n = len(mice)
        roles: dict[str, str] = {}
        if n == 0:
            return roles

        # Prioritize existing coin holders & belt wearers as COURIERs
        rich_or_belt = sum(1 for m in mice if m.pocket.coins >= 2 or m.equipment.belt > 0)
        if n == 1:
            n_couriers = 1
        elif n <= 4:
            n_couriers = 2 if n >= 3 or rich_or_belt >= 2 else 1
        elif n <= 6:
            n_couriers = 3 if rich_or_belt >= 3 else 2
        else:
            n_couriers = 3 if rich_or_belt >= 2 else 2

        ranked_couriers = sorted(
            mice,
            key=lambda m: (
                1 if m.pocket.coins >= 2 else 0,
                m.pocket.coins,
                1 if m.equipment.belt > 0 else 0,
                1 if m.pocket.cheese >= 1 else 0,
                -manhattan(m.pos, exit_pt),
                m.id,
            ),
            reverse=True,
        )
        courier_ids: set[str] = set()
        for m in ranked_couriers[:n_couriers]:
            roles[m.id] = MouseRole.COURIER
            courier_ids.add(m.id)
        # Also mark any overflow heavy-coin holder (>=4 coins or >=3 near center) as COURIER
        for m in mice:
            if m.id not in courier_ids and (
                m.pocket.coins >= 4 or (m.pocket.coins >= 3 and manhattan(m.pos, exit_pt) < 140)
            ):
                roles[m.id] = MouseRole.COURIER
                courier_ids.add(m.id)

        rem = [m for m in mice if m.id not in courier_ids]
        n_sappers = 0 if len(rem) == 0 else (2 if (n >= 5 and len(rem) >= 4) else 1)
        if n_sappers > 0:
            ranked_sappers = sorted(
                rem,
                key=lambda m: (
                    1 if m.hp == 100 else 0,
                    1 if m.pocket.coins <= 1 else 0,
                    -m.pocket.coins,
                    1 if m.equipment.cap > 0 else 0,
                    1 if m.pocket.cheese >= 1 else 0,
                    m.hp,
                    -manhattan(m.pos, exit_pt),
                ),
                reverse=True,
            )
            for m in ranked_sappers[:n_sappers]:
                roles[m.id] = MouseRole.SAPPER

        for m in mice:
            if m.id not in roles:
                roles[m.id] = MouseRole.ESCORT
        return roles

    def _convoy_role_weights(
        self,
        role: str,
        survival_endgame: bool = False,
        fragile: bool = False,
        unverified_penalty: float = 1.8,
    ) -> tuple[float, float, float]:
        """Return (unknown_cost, visited_weight, unverified_cost) for weighted A*."""
        if survival_endgame:
            return (14.0, 0.0, 3.0)
        unv_w = unverified_penalty if fragile else 1.0
        if role == MouseRole.SAPPER:
            return (1.25, 0.05, unv_w)
        if role == MouseRole.COURIER:
            return (3.5, 0.0, unv_w)
        return (2.2, 0.1, unv_w)

    def _plan_convoy_astar_path(
        self,
        mouse: Mouse,
        goal: Coord,
        goal_set: Optional[set[Coord]],
        role: str,
        blocked: set[Coord],
        trap_penalties: dict[Coord, float],
        reserved_steps: set[tuple[int, Coord]],
        reserved_ends: set[Coord],
        turn_no: int,
        reroute_active: bool = False,
        survival_endgame: bool = False,
        max_expansions: int = 1200,
    ) -> list[Coord]:
        """Cached weighted A* pathfinding for convoy roles (< 80ms turn budget)."""
        if mouse.pos == goal or (goal_set and mouse.pos in goal_set):
            return []

        fragile = (
            mouse.hp <= 50
            and mouse.equipment.cap == 0
            and bool(self.world.verified_safe_cells)
        )
        unk_cost, vis_weight, unv_cost = self._convoy_role_weights(
            role, survival_endgame, fragile=fragile, unverified_penalty=_unverified_step_cost(mouse)
        )
        walkable = self.world.walkable_cells | {mouse.pos}
        ball_danger = self.world.ball_danger_cells
        ball_edges = self.world.ball_danger_edges
        dead_ends = self.world.dead_ends

        # Try reusing cached multi-turn route if prefix aligns and no new hazard blocks next 10 steps
        cached = self._cached_convoy_paths.get(mouse.id)
        if cached is not None and not reroute_active:
            c_goal, c_path, c_turn = cached
            same_goal = (c_goal == goal) or (
                goal_set is not None and (c_goal in goal_set or manhattan(c_goal, goal) <= 2)
            )
            if same_goal and (turn_no - c_turn) <= 4 and c_path:
                start_idx = -1
                if c_path[0] == mouse.pos:
                    start_idx = 1
                elif manhattan(mouse.pos, c_path[0]) == 1:
                    start_idx = 0
                else:
                    for idx, pt in enumerate(c_path[:10]):
                        if pt == mouse.pos:
                            start_idx = idx + 1
                            break
                if start_idx >= 0 and start_idx < len(c_path):
                    rem = c_path[start_idx:]
                    horizon = rem[:10]
                    prev = mouse.pos
                    valid = bool(horizon)
                    for step_idx, step in enumerate(horizon, 1):
                        if (
                            step in blocked
                            or step in ball_danger
                            or (prev, step) in ball_edges
                            or (step in trap_penalties and trap_penalties[step] >= 12.0)
                            or (step in dead_ends and mouse.pos not in dead_ends and (goal_set is None or step not in goal_set))
                            or (step_idx <= 5 and (step_idx, step) in reserved_steps)
                        ):
                            valid = False
                            break
                        prev = step
                    end_step = horizon[: mouse.speed][-1] if horizon else None
                    if (
                        valid
                        and end_step is not None
                        and end_step in trap_penalties
                        and trap_penalties[end_step] >= 12.0
                        and end_step != goal
                        and (goal_set is None or end_step not in goal_set)
                    ):
                        valid = False
                    if valid and horizon[-1] not in reserved_ends and (
                        len(rem) >= mouse.speed or rem[-1] == goal or (goal_set is not None and rem[-1] in goal_set)
                    ):
                        return rem[: mouse.speed]

        eff_blocked = blocked | ball_danger
        verified_arg = self.world.verified_safe_cells if unv_cost > 1.001 else None

        # Speed optimization (<80ms guaranteed): use greedy heuristic & bounded budget when goal is far in unknown maze
        far_unknown = manhattan(mouse.pos, goal) > 45 and goal not in walkable
        eff_expansions = min(max_expansions, 450) if far_unknown else max_expansions
        eff_h_weight = 1.35 if far_unknown else 1.0

        if goal_set and len(goal_set) > 1 and manhattan(mouse.pos, goal) <= 25:
            path = astar_to_any(
                start=mouse.pos,
                goals=goal_set,
                walkable=walkable,
                blocked=eff_blocked,
                allow_unknown=True,
                unknown_cost=unk_cost,
                verified_safe=verified_arg,
                unverified_cost=unv_cost,
                teleport_links=self.world.teleport_links if role != MouseRole.COURIER else None,
                dead_ends=dead_ends,
                dead_end_cost=45.0,
                reserved_steps=reserved_steps,
                reserved_ends=reserved_ends,
                step_penalties=trap_penalties or None,
                max_expansions=eff_expansions,
                reserved_end_max_step=mouse.speed,
            )
            if path:
                self._cached_convoy_paths[mouse.id] = (path[-1], list(path), turn_no)
                return path[: mouse.speed]

        path = astar_toward_point(
            start=mouse.pos,
            target=goal,
            walkable=walkable,
            blocked=eff_blocked,
            allow_unknown=True,
            unknown_cost=unk_cost,
            max_expansions=eff_expansions,
            visited_counts=self.world.visited_counts,
            visited_weight=vis_weight,
            step_penalties=trap_penalties or None,
            verified_safe=verified_arg,
            unverified_cost=unv_cost,
            teleport_links=self.world.teleport_links if role != MouseRole.COURIER else None,
            dead_ends=dead_ends,
            dead_end_cost=45.0,
            reserved_steps=reserved_steps,
            reserved_ends=reserved_ends,
            heuristic_weight=eff_h_weight,
            reserved_end_max_step=mouse.speed,
        )
        if path:
            self._cached_convoy_paths[mouse.id] = (goal, list(path), turn_no)
            return path[: mouse.speed]
        return []

    def _select_convoy_loot_target(
        self,
        mouse: Mouse,
        role: str,
        exit_pt: Coord,
        blocked: set[Coord],
        claimed_loot: set[Coord],
        reserved_end_cells: set[Coord],
        trap_penalties: dict[Coord, float],
        max_detour: int = 6,
    ) -> Optional[Coord]:
        """Select nearby opportunistic coin/cheese/bag along the route toward EXIT within <= max_detour."""
        cur_exit_d = manhattan(mouse.pos, exit_pt)
        need_coins = mouse.pocket.coins < mouse.max_coins
        need_cheese = mouse.pocket.cheese < mouse.max_cheese
        best_pos: Optional[Coord] = None
        best_score = -1e9
        max_direct = max_detour + 4

        fragile = (
            mouse.hp <= 50
            and mouse.equipment.cap == 0
            and bool(self.world.verified_safe_cells)
        )

        def _consider(pos: Coord, base_val: float) -> None:
            nonlocal best_pos, best_score
            if (
                pos == mouse.pos
                or pos in claimed_loot
                or pos in reserved_end_cells
                or pos in blocked
                or pos in self.world.ball_danger_cells
                or (pos in trap_penalties and trap_penalties[pos] >= 50.0)
            ):
                return
            if fragile and pos not in self.world.verified_safe_cells:
                return
            d_m = manhattan(mouse.pos, pos)
            is_piracy_bag = pos in self.world.piracy_bags and role == MouseRole.COURIER and need_coins
            if d_m > (14 if is_piracy_bag else max_direct):
                return
            detour = (d_m + manhattan(pos, exit_pt)) - cur_exit_d
            if not is_piracy_bag and detour > max_detour * 2 and d_m > max_detour:
                return
            if is_piracy_bag and detour > 14 and d_m > 10:
                return
            if self.world.is_stagnating(mouse.id) and d_m > 3:
                return
            sc = base_val - d_m * 4.5 - max(0, detour) * 2.0
            if pos in self.world.verified_safe_cells:
                sc += 6.0
            if sc > best_score:
                best_score = sc
                best_pos = pos

        if need_coins and role != MouseRole.SAPPER:
            for cpos, cnt in self.world.coins.items():
                if cnt > 0:
                    _consider(cpos, 85.0 + min(cnt, 3) * 15.0)
        elif need_coins and role == MouseRole.SAPPER and manhattan(mouse.pos, exit_pt) > 30:
            for cpos, cnt in self.world.coins.items():
                if cnt > 0 and manhattan(mouse.pos, cpos) <= 4:
                    _consider(cpos, 55.0)

        if need_cheese:
            cheese_val = 115.0 if mouse.pocket.cheese == 0 else (72.0 if mouse.pocket.cheese < 2 else 30.0)
            if mouse.hp <= 60 and mouse.pocket.cheese == 0:
                cheese_val += 35.0
            for chpos, cnt in self.world.cheese.items():
                if cnt > 0:
                    _consider(chpos, cheese_val)

        # Bags (including revealed_bags and high-priority piracy drop caches)
        all_bags: dict[Coord, LootBag] = dict(self.world.bags)
        for rp, rbag in self.world.revealed_bags.items():
            if rp not in all_bags:
                all_bags[rp] = rbag
        for pp, (pbag, exp) in self.world.piracy_bags.items():
            if exp > max(0, self.world.last_update_turn):
                all_bags[pp] = pbag
        turn = max(0, self.world.last_update_turn)
        for bpos, bag in all_bags.items():
            is_piracy_spot = bpos in self.world.piracy_bags and self.world.piracy_bags[bpos][1] > turn
            if not is_piracy_spot and self.world.ignored_bags.get(bpos, 0) > turn:
                continue
            if self.world.ignored_bags_by_mouse.get((mouse.id, bpos), 0) > turn:
                continue
            val = 0.0
            if bag.coins > 0 and need_coins:
                val += 75.0 + bag.coins * 15.0 + (65.0 if is_piracy_spot else 0.0)
            elif is_piracy_spot and need_coins:
                val += 140.0
            if bag.cheese > 0 and need_cheese:
                val += 55.0 if mouse.pocket.cheese < 2 else 22.0
            if bag.belt > 0 and mouse.equipment.belt == 0:
                val += 80.0 if role == MouseRole.COURIER else 55.0
            if bag.cap > 0 and mouse.equipment.cap == 0:
                val += 75.0 if role == MouseRole.SAPPER else 52.0
            if bag.boots > 0 and mouse.equipment.boots == 0:
                val += 70.0
            if bag.armor > 0 and mouse.equipment.armor == 0:
                val += 65.0
            is_mystery = (
                bag.coins == 0 and bag.cheese == 0 and bag.armor == 0
                and bag.belt == 0 and bag.boots == 0 and bag.cap == 0
            )
            if is_mystery and self.world.checked_mystery_bags.get(bpos, 0) <= turn:
                val += 42.0 if role != MouseRole.COURIER or mouse.pocket.coins < 3 else 18.0
            if val > 0.0:
                _consider(bpos, val)

        return best_pos

    def _select_sapper_frontier(
        self,
        mouse: Mouse,
        lead_courier_pos: Coord,
        exit_pt: Coord,
        comp_active: list[Coord],
        blocked: set[Coord],
        trap_penalties: dict[Coord, float],
        reroute_active: bool,
    ) -> Coord:
        """Choose an exploration frontier 2-5 cells ahead of couriers toward EXIT (or exit_pt)."""
        if not comp_active:
            return exit_pt
        lead_d = manhattan(lead_courier_pos, exit_pt)
        best_f: Optional[Coord] = None
        best_sc = -1e9
        for f in comp_active:
            if f in blocked or (f in trap_penalties and trap_penalties[f] >= 50.0):
                continue
            if not self.world.has_open_unknown_neighbor(f):
                continue
            df_exit = manhattan(f, exit_pt)
            df_mouse = manhattan(mouse.pos, f)
            df_lead = manhattan(lead_courier_pos, f)
            if df_mouse > 35:
                continue
            ahead_gain = lead_d - df_exit  # positive = closer to EXIT than lead courier
            if reroute_active:
                sc = ahead_gain * 3.0 - df_mouse * 1.4 - self.world.visited_counts.get(f, 0) * 3.0
            else:
                if ahead_gain <= 0 or ahead_gain > 18:
                    continue
                ideal_gap = abs(df_lead - 4)
                sc = 120.0 + ahead_gain * 6.0 - ideal_gap * 8.0 - df_mouse * 2.0
            if sc > best_sc:
                best_sc = sc
                best_f = f
        return best_f if best_f is not None else exit_pt

    def _select_escort_point(
        self,
        mouse: Mouse,
        courier_center: Coord,
        exit_pt: Coord,
        enemies: list[EnemyMouse],
        blocked: set[Coord],
        reserved_ends: set[Coord],
    ) -> Coord:
        """Pick flank/rear escort position within 2-6 known walkable cells around courier center."""
        near_enemy = min(
            (e for e in enemies if manhattan(courier_center, e.pos) <= 14),
            key=lambda e: manhattan(courier_center, e.pos),
            default=None,
        )
        cx, cy = courier_center
        if near_enemy is not None:
            dx = max(-1, min(1, near_enemy.pos[0] - cx))
            dy = max(-1, min(1, near_enemy.pos[1] - cy))
        else:
            dx = max(-1, min(1, exit_pt[0] - cx))
            dy = max(-1, min(1, exit_pt[1] - cy))

        side_sign = 1 if (sum(ord(ch) for ch in mouse.id) % 2 == 0) else -1
        px, py = (-dy * side_sign, dx * side_sign)
        walkable = self.world.walkable_cells
        for radius in (3, 4, 2, 5):
            cand = (
                cx + dx * max(1, radius - 1) + px * (1 if radius >= 3 else 0),
                cy + dy * max(1, radius - 1) + py * (1 if radius >= 3 else 0),
            )
            if (
                cand in walkable
                and cand not in blocked
                and cand not in reserved_ends
                and cand not in self.world.ball_danger_cells
                and cand not in self.world.dead_ends
            ):
                return cand
        # Search nearby walkable unreserved cells around courier_center before falling back to exit_pt
        best_alt: Optional[Coord] = None
        best_alt_sc = -1e9
        for ox in range(-4, 5):
            for oy in range(-4, 5):
                if abs(ox) + abs(oy) > 5:
                    continue
                cand = (cx + ox, cy + oy)
                if (
                    cand in walkable
                    and cand not in blocked
                    and cand not in reserved_ends
                    and cand not in self.world.ball_danger_cells
                    and cand not in self.world.dead_ends
                ):
                    sc = -abs(abs(ox) + abs(oy) - 2) * 3.0 + ox * dx * 2.0 + oy * dy * 2.0
                    if sc > best_alt_sc:
                        best_alt_sc = sc
                        best_alt = cand
        if best_alt is not None:
            return best_alt
        if courier_center in walkable and courier_center not in blocked and courier_center not in reserved_ends:
            return courier_center
        return exit_pt

    def _compute_brawl_zone(
        self,
        state: PlayerResponse,
        evac_goals: set[Coord],
    ) -> tuple[set[str], dict[Coord, float]]:
        """Detect epicenters where >= 2 foreign teams fight within radius 10 and compute edge-bypass penalties."""
        brawl_enemy_ids: set[str] = set()
        for e in state.enemy:
            teams_10 = {oe.teamId for oe in state.enemy if oe.teamId and manhattan(e.pos, oe.pos) <= 10}
            if len(teams_10) >= 2:
                brawl_enemy_ids.add(e.id)
        for m in state.mice:
            near_e = [e for e in state.enemy if manhattan(m.pos, e.pos) <= 10]
            if len({e.teamId for e in near_e if e.teamId}) >= 2:
                for e in near_e:
                    brawl_enemy_ids.add(e.id)

        brawl_penalties: dict[Coord, float] = {}
        if not brawl_enemy_ids:
            return brawl_enemy_ids, brawl_penalties

        walkable = self.world.walkable_cells
        for e in state.enemy:
            if e.id not in brawl_enemy_ids:
                continue
            ex, ey = e.pos
            for dx in range(-4, 5):
                rem = 4 - abs(dx)
                for dy in range(-rem, rem + 1):
                    cell = (ex + dx, ey + dy)
                    if cell in evac_goals or cell not in walkable:
                        continue
                    dist = abs(dx) + abs(dy)
                    pen = 36.0 if dist <= 2 else (24.0 if dist == 3 else 14.0)
                    if pen > brawl_penalties.get(cell, 0.0):
                        brawl_penalties[cell] = pen
        return brawl_enemy_ids, brawl_penalties

    def _apply_stagger_adjustment(
        self,
        mouse: Mouse,
        path: list[Coord],
        goal: Coord,
        goal_set: Optional[set[Coord]],
        planned_ally_ends: list[Coord],
        blocked: set[Coord],
        nav_penalties: dict[Coord, float],
        reserved_end_cells: set[Coord],
        reserved_steps: set[tuple[int, Coord]],
    ) -> list[Coord]:
        """Shift path endpoint onto an open parallel walkable lane so allies don't block each other's seenBy."""
        if not path or not planned_ally_ends:
            return path
        end = path[-1]
        if end == goal or (goal_set and end in goal_set):
            return path

        def _is_collinear_close(pt: Coord) -> Optional[bool]:
            for ax, ay in planned_ally_ends:
                if pt[0] == ax and 1 <= abs(pt[1] - ay) <= 3:
                    return True  # collinear vertically -> shift horizontally
                if pt[1] == ay and 1 <= abs(pt[0] - ax) <= 3:
                    return False  # collinear horizontally -> shift vertically
            return None

        col_mode = _is_collinear_close(end)
        if col_mode is None:
            return path

        walkable = self.world.walkable_cells
        own_spawn = self.world.spawn_cells | self.world.current_wave_spawn_cells
        cur_in_spawn = mouse.pos in own_spawn
        fragile = (
            mouse.hp <= 50
            and mouse.equipment.cap == 0
            and bool(self.world.verified_safe_cells)
        )
        base_anchors = [end] + ([path[-2]] if len(path) >= 2 else [])
        perps = ((-1, 0), (1, 0)) if col_mode else ((0, -1), (0, 1))
        cands: list[Coord] = []
        base_gd = manhattan(end, goal)
        for bx, by in base_anchors:
            for dx, dy in perps:
                alt = (bx + dx, by + dy)
                if alt in cands or alt == mouse.pos or alt not in walkable:
                    continue
                if (
                    alt in blocked
                    or alt in reserved_end_cells
                    or alt in self.world.ball_danger_cells
                    or (alt in self.world.dead_ends and mouse.pos not in self.world.dead_ends)
                    or (not cur_in_spawn and alt in own_spawn)
                    or nav_penalties.get(alt, 0.0) >= 12.0
                    or (fragile and alt not in self.world.verified_safe_cells)
                    or _is_collinear_close(alt) is not None
                    or manhattan(alt, goal) > base_gd + 1
                ):
                    continue
                cands.append(alt)

        if not cands:
            return path

        scan = local_bfs_scan(
            start=mouse.pos,
            walkable=walkable,
            blocked=blocked | (set() if cur_in_spawn else own_spawn),
            max_radius=mouse.speed,
            max_nodes=48,
            verified_safe=self.world.verified_safe_cells,
            unverified_cost=14.0 if fragile else 1.5,
            dead_ends=self.world.dead_ends,
            reserved_steps=reserved_steps,
            reserved_ends=reserved_end_cells,
        )
        best_alt: Optional[list[Coord]] = None
        best_key: Optional[tuple[int, float, int]] = None
        for alt in cands:
            d_alt = scan.dist.get(alt)
            if d_alt is None or d_alt == 0 or d_alt > mouse.speed:
                continue
            p_alt = scan.reconstruct(alt)
            if not p_alt or any(nav_penalties.get(s, 0.0) >= 12.0 for s in p_alt):
                continue
            key = (manhattan(alt, goal), scan.cost.get(alt, float(d_alt)), -len(p_alt))
            if best_key is None or key < best_key:
                best_key = key
                best_alt = p_alt[: mouse.speed]
        return best_alt if best_alt is not None else path

    def _decide_convoy(
        self,
        state: PlayerResponse,
        turns_left: int,
        deadline: float,
    ) -> CommandPlayer:
        """Armored Convoy strategy: roles (COURIER/SAPPER/ESCORT), weighted A* to EXIT, cooldown traps, L=0 waves."""
        exit_pt = self.world.exit_point
        evac_goals = self.world.evac_cells or {exit_pt}
        next_turn = state.turnNo + 1
        exp_age = self.world.expedition_age(state.turnNo)
        endgame = state.turnNo >= 860 or turns_left <= 40

        roles = self._assign_convoy_roles(state.mice, exit_pt)
        self.convoy_roles = roles

        couriers = [m for m in state.mice if roles.get(m.id) == MouseRole.COURIER] or list(state.mice)
        protected_couriers = [
            m
            for m in state.mice
            if m.pocket.coins >= 1 or (len(state.mice) >= 2 and roles.get(m.id) == MouseRole.COURIER)
        ]
        convoy_restricted_courier_ids = {m.id for m in state.mice if m.pocket.coins >= 2}
        courier_center = (
            sum(m.pos[0] for m in couriers) // len(couriers),
            sum(m.pos[1] for m in couriers) // len(couriers),
        )
        courier_lead = min(couriers, key=lambda m: manhattan(m.pos, exit_pt))

        # Anti-stall convoy detection (< 10 cells displacement over 6 turns -> explore fresh branch)
        if state.turnNo > self.convoy_reroute_until_turn and exp_age >= 6:
            ref_old: Optional[Coord] = None
            for t_old, p_old in self.convoy_center_history:
                if 6 <= (state.turnNo - t_old) <= 8:
                    ref_old = p_old
                    break
            if ref_old is not None and manhattan(courier_center, ref_old) < 10:
                self.convoy_reroute_until_turn = state.turnNo + 6
                self.convoy_center_history.clear()
        self.convoy_center_history.append((state.turnNo, courier_center))
        reroute_active = state.turnNo <= self.convoy_reroute_until_turn

        ready_couriers = sum(
            1
            for m in couriers
            if m.pocket.coins >= (5 if m.equipment.belt > 0 else 4)
            or (m.pocket.coins >= 3 and manhattan(m.pos, exit_pt) < 140)
        )
        convoy_breakthrough = (ready_couriers >= 2) or (
            len(couriers) == 1 and ready_couriers == 1
        ) or (exp_age >= 45 and any(m.pocket.coins >= 3 for m in state.mice))

        trap_penalties = self.world.active_trap_penalties(state.turnNo, penalty=60.0)
        brawl_enemy_ids, brawl_penalties = self._compute_brawl_zone(state, evac_goals)
        convoy_blocked_base = self.world.blocked_for_mouse(
            state.mice[0], next_turn, include_balls=True, include_traps=False, left_spawn=False
        )
        dash_blocked_no_spawn = convoy_blocked_base | set(trap_penalties)
        dash_blocked_with_spawn = (
            dash_blocked_no_spawn
            | self.world.spawn_cells
            | self.world.current_wave_spawn_cells
        )

        enemy_cells: set[Coord] = {e.pos for e in state.enemy}
        stationary_enemy_cells: set[Coord] = {
            e.pos
            for e in state.enemy
            if not e.walked or self.world.enemy_afk_turns.get(e.id, 0) >= 1
        }

        commands: dict[str, CommandMouse] = {}
        planned_paths: dict[str, list[Coord]] = {}
        stationary_ally_cells: set[Coord] = set()
        planned_ally_ends: list[Coord] = []
        reserved_end_cells: set[Coord] = set(enemy_cells)
        reserved_steps: set[tuple[int, Coord]] = set()
        claimed_loot: set[Coord] = set()
        self._blind_exit_mice.clear()

        # Phase 3 Step A: Strict courier auto-heal (coins >= 2 & hp <= 50 -> instant heal: 1) + low-HP heal
        saved_eval_cache: dict[str, tuple[Optional[str], int, int, list[EnemyMouse]]] = {}
        for mouse in state.mice:
            if mouse.pocket.cheese <= 0 or mouse.hp >= 100:
                continue
            in_ball_danger = mouse.pos in self.world.ball_danger_cells
            courier_urgent_heal = mouse.pocket.coins >= 2 and mouse.hp <= 50
            # Include immune enemies with dashCooldown == 0 (they can break immunity to dash us this turn)
            ready_threat_near = any(
                e.dashCooldown == 0
                and manhattan(mouse.pos, e.pos) <= (10 if e.equipment.boots > 0 else 8) + (3 if e.pocket.cheese > 0 else 0) + 1
                for e in state.enemy
            )
            wants_heal = (
                (courier_urgent_heal and not in_ball_danger)
                or (mouse.hp <= 50 and ready_threat_near)
                or (not in_ball_danger and mouse.hp <= 45)
                or (not in_ball_danger and mouse.hp <= 60 and mouse.pocket.cheese >= 2 and ready_threat_near)
            )
            if wants_heal:
                if ready_threat_near and not in_ball_danger:
                    ev = self._evaluate_defensive_save(mouse, state.enemy, dash_blocked_no_spawn)
                    saved_eval_cache[mouse.id] = ev
                    save_f, cur_eff_dmg, _, threats = ev
                    if threats and min(100, mouse.hp + 50) <= cur_eff_dmg and (
                        save_f is not None or mouse.dashCooldown == 0
                    ):
                        continue
                self.mouse_states[mouse.id] = roles.get(mouse.id, MouseRole.SUPPORT_BACKLINE)
                commands[mouse.id] = CommandMouse(id=mouse.id, heal=1)
                stationary_ally_cells.add(mouse.pos)
                planned_ally_ends.append(mouse.pos)
                reserved_end_cells.add(mouse.pos)
                for step_idx in range(1, 8):
                    reserved_steps.add((step_idx, mouse.pos))

        # Phase 4-5: Synchronized Focus Fire dashes (couriers coins>=2 restricted strictly to safe on-path kills)
        ready_mice = [
            m
            for m in state.mice
            if m.id not in commands
            and m.dashCooldown == 0
            and m.pos not in self.world.ball_danger_cells
        ]
        combat_enemies = [
            e
            for e in state.enemy
            if manhattan(courier_center, e.pos) <= 20
            or any(manhattan(m.pos, e.pos) <= 14 for m in state.mice)
        ]
        focus_plans, assigned_dashes = self._score_and_plan_focus_fire(
            state=state,
            ready_mice=ready_mice,
            ring_enemies=combat_enemies,
            pack_center=courier_center,
            dash_blocked_no_spawn=dash_blocked_no_spawn,
            dash_blocked_with_spawn=dash_blocked_with_spawn,
            stationary_phase4_cells=stationary_ally_cells,
            enemy_cells=enemy_cells,
            center=exit_pt,
            ring_r=None,
            forced_march_active=False,
            minority_flee=(len(state.mice) <= 2 and len([e for e in state.enemy if manhattan(courier_center, e.pos) <= 14]) >= 3),
            early_wave_lock=False,
            convoy_mode=True,
            protected_couriers=protected_couriers,
            convoy_restricted_courier_ids=convoy_restricted_courier_ids,
            brawl_enemy_ids=brawl_enemy_ids,
        )
        instant_kill_available = any(p.guaranteed_kill for p in focus_plans)

        if self.wave_evacuated_count == 0 and self._should_recall(state, turns_left, instant_kill_available):
            self._prev_lethal_dashes.clear()
            return CommandPlayer(roundId=state.roundId, turnNo=state.turnNo, mice=[], recall=True)

        assigned_dmgs: dict[str, list[int]] = {}
        for mid, dc in assigned_dashes.items():
            self.mouse_states[mid] = MouseRole.HUNTER
            commands[mid] = CommandMouse(
                id=mid,
                target=dc.enemy.id,
                path=[[p[0], p[1]] for p in dc.path],
                boost=True if dc.use_boost else None,
            )
            assigned_dmgs.setdefault(dc.enemy.id, []).append(dc.damage)
            stop_c = dc.stop_cell
            stationary_ally_cells.add(stop_c)
            planned_ally_ends.append(stop_c)
            reserved_end_cells.add(stop_c)
            for step_idx in range(1, 8):
                cell = dc.path[step_idx - 1] if step_idx - 1 < len(dc.path) else stop_c
                reserved_steps.add((step_idx, cell))

        doomed_enemy_ids: set[str] = set()
        for p in focus_plans:
            dmgs = assigned_dmgs.get(p.enemy.id, ())
            post = (sum(dmgs) - max(dmgs)) if (dmgs and p.enemy.equipment.armor > 0) else sum(dmgs)
            if post > 0:
                self._record_dash_outcome(p.enemy, post)
            if post >= p.enemy.hp:
                doomed_enemy_ids.add(p.enemy.id)
        live_focus_plans = [p for p in focus_plans if p.enemy.id not in doomed_enemy_ids]

        # Phase 3 Step B: defensive facing save & emergency escape dash
        non_volley_positions = {m.pos for m in state.mice if m.id not in commands}
        remaining_mice: list[Mouse] = []
        for mouse in state.mice:
            if mouse.id in commands:
                continue
            save_facing, cur_eff_dmg, best_eff_dmg, threats = (
                saved_eval_cache[mouse.id]
                if mouse.id in saved_eval_cache
                else self._evaluate_defensive_save(mouse, state.enemy, dash_blocked_no_spawn)
            )
            severe_threat = bool(threats) and (
                cur_eff_dmg >= mouse.hp or (mouse.hp <= 70 and cur_eff_dmg >= 50)
            )
            heal_survives = mouse.pocket.cheese >= 1 and min(100, mouse.hp + 50) > cur_eff_dmg
            if severe_threat and mouse.hp <= 50 and heal_survives and mouse.pos not in self.world.ball_danger_cells:
                self.mouse_states[mouse.id] = roles.get(mouse.id, MouseRole.SUPPORT_BACKLINE)
                commands[mouse.id] = CommandMouse(id=mouse.id, heal=1)
                stationary_ally_cells.add(mouse.pos)
                planned_ally_ends.append(mouse.pos)
                reserved_end_cells.add(mouse.pos)
                for step_idx in range(1, 8):
                    reserved_steps.add((step_idx, mouse.pos))
                continue
            if save_facing is not None:
                self.mouse_states[mouse.id] = roles.get(mouse.id, MouseRole.SUPPORT_BACKLINE)
                commands[mouse.id] = CommandMouse(id=mouse.id, facing=save_facing)
                stationary_ally_cells.add(mouse.pos)
                planned_ally_ends.append(mouse.pos)
                reserved_end_cells.add(mouse.pos)
                for step_idx in range(1, 8):
                    reserved_steps.add((step_idx, mouse.pos))
                continue
            if threats and best_eff_dmg >= mouse.hp and mouse.dashCooldown == 0:
                dodge_occupied = stationary_ally_cells | (non_volley_positions - {mouse.pos})
                dodge_res = self._find_emergency_dodge_dash(
                    mouse=mouse,
                    enemies=state.enemy,
                    threats=threats,
                    dash_blocked_no_spawn=dash_blocked_no_spawn,
                    dash_blocked_with_spawn=dash_blocked_with_spawn,
                    stationary_phase4_cells=dodge_occupied,
                    enemy_cells=enemy_cells,
                )
                if dodge_res is not None:
                    d_enemy, dp, use_boost, dmg, stop_c = dodge_res
                    self.mouse_states[mouse.id] = roles.get(mouse.id, MouseRole.SUPPORT_BACKLINE)
                    commands[mouse.id] = CommandMouse(
                        id=mouse.id,
                        target=d_enemy.id,
                        path=[[p[0], p[1]] for p in dp],
                        boost=True if use_boost else None,
                    )
                    non_volley_positions.discard(mouse.pos)
                    stationary_ally_cells.add(stop_c)
                    planned_ally_ends.append(stop_c)
                    reserved_end_cells.add(stop_c)
                    for step_idx in range(1, 8):
                        cell = dp[step_idx - 1] if step_idx - 1 < len(dp) else stop_c
                        reserved_steps.add((step_idx, cell))
                    if d_enemy.equipment.armor == 0 and dmg >= d_enemy.hp:
                        self._record_dash_outcome(d_enemy, dmg)
                    continue
            if severe_threat and mouse.hp <= 50 and mouse.pocket.cheese >= 1 and mouse.pos not in self.world.ball_danger_cells:
                self.mouse_states[mouse.id] = roles.get(mouse.id, MouseRole.SUPPORT_BACKLINE)
                commands[mouse.id] = CommandMouse(id=mouse.id, heal=1)
                stationary_ally_cells.add(mouse.pos)
                planned_ally_ends.append(mouse.pos)
                reserved_end_cells.add(mouse.pos)
                for step_idx in range(1, 8):
                    reserved_steps.add((step_idx, mouse.pos))
                continue
            remaining_mice.append(mouse)

        blind_sort = bool(self.world.walls) and any(
            m.id not in self.world.left_spawn_mice
            and sum(
                1
                for dx in range(-4, 5)
                for dy in range(-4, 5)
                if abs(dx) + abs(dy) <= 4
                and (m.pos[0] + dx, m.pos[1] + dy) in self.world.walkable_cells
            )
            < 25
            for m in remaining_mice
        )
        role_order = {MouseRole.SAPPER: 0, MouseRole.COURIER: 1, MouseRole.ESCORT: 2}
        remaining_mice.sort(
            key=lambda m: (
                0 if (blind_sort and m.id not in self.world.left_spawn_mice) else 1,
                manhattan(m.pos, exit_pt) if (blind_sort and m.id not in self.world.left_spawn_mice) else 0,
                role_order.get(roles.get(m.id, MouseRole.ESCORT), 2),
                manhattan(m.pos, exit_pt),
                -m.hp,
            )
        )
        phase7_order = {m.id: idx for idx, m in enumerate(remaining_mice)}

        pass2_no_spawn = convoy_blocked_base | stationary_enemy_cells if stationary_enemy_cells else convoy_blocked_base
        pass2_with_spawn = pass2_no_spawn | self.world.spawn_cells | self.world.current_wave_spawn_cells

        for mouse in remaining_mice:
            role = roles.get(mouse.id, MouseRole.ESCORT)
            self.mouse_states[mouse.id] = role
            base_ref = pass2_with_spawn if mouse.id in self.world.left_spawn_mice else pass2_no_spawn
            if stationary_ally_cells or mouse.pos in base_ref:
                mouse_blocked = base_ref | stationary_ally_cells
                mouse_blocked.discard(mouse.pos)
            else:
                mouse_blocked = base_ref

            if time.monotonic() > deadline:
                cmd, path = self._anytime_fallback(
                    mouse, mouse_blocked, reserved_end_cells, reserved_steps, state.enemy
                )
                commands[mouse.id] = cmd
                if path:
                    self._reserve_mouse_path(
                        mouse.id, path, planned_paths, reserved_end_cells, reserved_steps
                    )
                else:
                    stationary_ally_cells.add(mouse.pos)
                    reserved_end_cells.add(mouse.pos)
                continue

            path: list[Coord] = []
            turn_dir: Optional[str] = None
            left_spawn = mouse.id in self.world.left_spawn_mice
            _, comp_active, _, _ = self.world.get_connected_component_bundle(
                mouse.pos, left_spawn=left_spawn, center=exit_pt
            )

            # 1) Blind spawn room (<25 cells enclosed by walls without visible exit) -> step out to EXIT
            if not left_spawn and bool(self.world.walls):
                local_scan = local_bfs_scan(
                    start=mouse.pos,
                    walkable=self.world.walkable_cells,
                    blocked=mouse_blocked,
                    max_radius=6,
                    max_nodes=35,
                )
                if len(local_scan.visited_order) < 25:
                    xs_s = [c[0] for c in local_scan.visited_order]
                    ys_s = [c[1] for c in local_scan.visited_order]
                    span_x = (max(xs_s) - min(xs_s)) if xs_s else 0
                    span_y = (max(ys_s) - min(ys_s)) if ys_s else 0
                    sc_set = set(local_scan.visited_order)
                    has_int = any(
                        c in self.world.coins or c in self.world.cheese or c in self.world.bags
                        for c in sc_set
                    ) or any(e.pos in sc_set for e in state.enemy)
                    if span_x <= 5 and span_y <= 5 and not has_int:
                        b_path = self._plan_blind_spawn_exit(
                            mouse=mouse,
                            scan=local_scan,
                            blocked=mouse_blocked,
                            reserved_end_cells=reserved_end_cells,
                            reserved_steps=reserved_steps,
                            center=exit_pt,
                        )
                        if b_path:
                            self.mouse_states[mouse.id] = MouseRole.SPAWN_EXIT
                            self._blind_exit_mice.add(mouse.id)
                            path = b_path

            # 2) Convoy movement per role & phase
            dist_exit = manhattan(mouse.pos, exit_pt)
            can_reach_exit = (dist_exit // max(1, mouse.speed)) <= max(1, turns_left - 2)
            survival_endgame = endgame and (mouse.pocket.coins == 0 or not can_reach_exit)

            if not path:
                # Threat kite check when hurt/on cooldown or endgame survival near cd<=1 enemies (including immune at cd<=1!)
                needs_kite = survival_endgame or mouse.hp <= 50 or mouse.dashCooldown > 0
                cd1_near = (
                    [
                        e
                        for e in state.enemy
                        if e.id not in doomed_enemy_ids
                        and e.dashCooldown <= 1
                        and manhattan(mouse.pos, e.pos)
                        <= (10 if e.equipment.boots > 0 else 8)
                        + (3 if e.pocket.cheese > 0 else 0)
                        + (2 if survival_endgame else 0)
                    ]
                    if needs_kite
                    else []
                )
                if cd1_near and (survival_endgame or role != MouseRole.COURIER or dist_exit > mouse.speed):
                    d_ranges_kite = [
                        (
                            e.pos,
                            (10 if e.equipment.boots > 0 else 8) + (3 if e.pocket.cheese > 0 else 0),
                        )
                        for e in cd1_near
                    ]
                    kite_scan = local_bfs_scan(
                        start=mouse.pos,
                        walkable=self.world.walkable_cells,
                        blocked=mouse_blocked | set(trap_penalties),
                        max_radius=max(8, mouse.speed + 2),
                        max_nodes=180,
                        verified_safe=self.world.verified_safe_cells,
                        unverified_cost=1.5,
                        dead_ends=self.world.dead_ends,
                        reserved_steps=reserved_steps,
                        reserved_ends=reserved_end_cells,
                    )
                    retreat_p = self._plan_support_kite(
                        mouse=mouse,
                        scan=kite_scan,
                        dangerous_enemies=cd1_near,
                        pack_center=courier_center,
                        reserved_end_cells=reserved_end_cells,
                        center=exit_pt,
                        ring_r=None,
                        danger_ranges=d_ranges_kite,
                        convoy_retreat_target=courier_center if mouse.pos != courier_center else exit_pt,
                    )
                    if retreat_p:
                        path = retreat_p

            if not path:
                goal: Coord = exit_pt
                goal_set: Optional[set[Coord]] = evac_goals
                eff_role = role

                evac_phase = (
                    (self.wave_evacuated_count >= 1 and (dist_exit <= 90 or mouse.pocket.coins >= 1))
                    or (endgame and mouse.pocket.coins >= 1 and can_reach_exit)
                )

                if survival_endgame:
                    # Stay in verified safe cells / pull slightly away from frontline threats without blind fog
                    eff_role = MouseRole.ESCORT
                    goal_set = None
                    if self.world.verified_safe_cells:
                        safe_hold = min(
                            (
                                c
                                for c in self.world.verified_safe_cells
                                if c not in mouse_blocked and c not in reserved_end_cells and manhattan(mouse.pos, c) <= 12
                            ),
                            key=lambda c: manhattan(mouse.pos, c) - min((manhattan(c, e.pos) for e in state.enemy), default=0) * 2,
                            default=mouse.pos,
                        )
                        goal = safe_hold
                    else:
                        goal = mouse.pos
                elif evac_phase:
                    goal = exit_pt
                    goal_set = evac_goals
                elif role == MouseRole.COURIER:
                    courier_full = (
                        mouse.pocket.coins >= mouse.max_coins
                        or mouse.pocket.coins >= 4
                        or (mouse.equipment.belt > 0 and mouse.pocket.coins >= 5)
                        or (mouse.pocket.coins >= 3 and dist_exit < 140)
                        or convoy_breakthrough
                    )
                    if courier_full:
                        # Quick cheese pickup strictly <= 2 steps away if empty on cheese
                        if mouse.pocket.cheese == 0:
                            q_loot = self._select_convoy_loot_target(
                                mouse, role, exit_pt, mouse_blocked, claimed_loot, reserved_end_cells, trap_penalties, max_detour=2
                            )
                            if q_loot is not None and q_loot in self.world.cheese:
                                goal = q_loot
                                goal_set = {q_loot}
                                claimed_loot.add(q_loot)
                        if goal == exit_pt and reroute_active:
                            alt_f = self._select_sapper_frontier(
                                mouse, mouse.pos, exit_pt, comp_active, mouse_blocked, trap_penalties, True
                            )
                            if alt_f != exit_pt:
                                goal = alt_f
                                goal_set = {alt_f}
                    else:
                        loot_t = self._select_convoy_loot_target(
                            mouse, role, exit_pt, mouse_blocked, claimed_loot, reserved_end_cells, trap_penalties, max_detour=6
                        )
                        if loot_t is not None:
                            goal = loot_t
                            goal_set = {loot_t}
                            claimed_loot.add(loot_t)
                        elif reroute_active:
                            alt_f = self._select_sapper_frontier(
                                mouse, mouse.pos, exit_pt, comp_active, mouse_blocked, trap_penalties, True
                            )
                            if alt_f != exit_pt:
                                goal = alt_f
                                goal_set = {alt_f}
                elif role == MouseRole.SAPPER:
                    loot_t = self._select_convoy_loot_target(
                        mouse, role, exit_pt, mouse_blocked, claimed_loot, reserved_end_cells, trap_penalties, max_detour=4
                    )
                    if loot_t is not None and (
                        loot_t in self.world.cheese
                        or (loot_t in self.world.bags and (self.world.bags[loot_t].cap > 0 or self.world.bags[loot_t].cheese > 0))
                    ):
                        goal = loot_t
                        goal_set = {loot_t}
                        claimed_loot.add(loot_t)
                    else:
                        sap_f = self._select_sapper_frontier(
                            mouse,
                            courier_lead.pos,
                            exit_pt,
                            comp_active,
                            mouse_blocked,
                            trap_penalties,
                            reroute_active,
                        )
                        goal = sap_f
                        goal_set = evac_goals if sap_f == exit_pt else {sap_f}
                else:
                    # ESCORT: protect couriers (#1), piracy/free intercepts (#2, skip brawls), gear pickup, or screen
                    near_plan = next(
                        (
                            p
                            for p in sorted(
                                live_focus_plans,
                                key=lambda fp: (
                                    0 if fp.threatens_courier else (1 if fp.is_piracy_target else 2),
                                    -fp.score,
                                ),
                            )
                            if p.enemy.immunityTurns <= 2
                            and not p.in_brawl
                            and p.enemy.id not in brawl_enemy_ids
                            and (
                                (p.threatens_courier and manhattan(mouse.pos, p.enemy.pos) <= 16)
                                or (manhattan(p.enemy.pos, courier_center) <= 14 and manhattan(mouse.pos, p.enemy.pos) <= 14)
                            )
                        ),
                        None,
                    )
                    if near_plan is not None and mouse.hp > 50 and mouse.dashCooldown <= 1:
                        local_esc_scan = local_bfs_scan(
                            start=mouse.pos,
                            walkable=self.world.walkable_cells,
                            blocked=mouse_blocked | set(trap_penalties) | set(brawl_penalties),
                            max_radius=10,
                            max_nodes=180,
                            verified_safe=self.world.verified_safe_cells,
                            unverified_cost=1.5,
                            dead_ends=self.world.dead_ends,
                            reserved_steps=reserved_steps,
                            reserved_ends=reserved_end_cells,
                        )
                        al_p, off_turn = self._plan_backstab_setup_or_turn(
                            mouse=mouse,
                            plan=near_plan,
                            scan=local_esc_scan,
                            scan_walkable=self.world.walkable_cells,
                            blocked=mouse_blocked | set(trap_penalties) | set(brawl_penalties),
                            reserved_end_cells=reserved_end_cells,
                            reserved_steps=reserved_steps,
                            unv_cost=1.5,
                            far_from_vuln=False,
                            kite_danger_ranges=[],
                        )
                        if al_p:
                            path = al_p
                        elif off_turn is not None:
                            turn_dir = off_turn
                    if not path and turn_dir is None:
                        loot_t = self._select_convoy_loot_target(
                            mouse, role, exit_pt, mouse_blocked, claimed_loot, reserved_end_cells, trap_penalties, max_detour=5
                        )
                        if loot_t is not None:
                            goal = loot_t
                            goal_set = {loot_t}
                            claimed_loot.add(loot_t)
                        elif not left_spawn:
                            goal = exit_pt
                            goal_set = evac_goals
                        else:
                            esc_pt = self._select_escort_point(
                                mouse, courier_center, exit_pt, state.enemy, mouse_blocked | set(brawl_penalties), reserved_end_cells
                            )
                            goal = esc_pt
                            goal_set = {esc_pt}

                if not path and turn_dir is None:
                    if goal == mouse.pos or (goal_set and mouse.pos in goal_set and goal in evac_goals):
                        if goal in evac_goals:
                            path = []
                    else:
                        skip_pen = (goal_set or {goal}) | evac_goals
                        nav_penalties = dict(trap_penalties)
                        if brawl_penalties:
                            for bk, bv in brawl_penalties.items():
                                if bk not in skip_pen and bv > nav_penalties.get(bk, 0.0):
                                    nav_penalties[bk] = bv
                        path = self._plan_convoy_astar_path(
                            mouse=mouse,
                            goal=goal,
                            goal_set=goal_set,
                            role=eff_role,
                            blocked=mouse_blocked,
                            trap_penalties=nav_penalties,
                            reserved_steps=reserved_steps,
                            reserved_ends=reserved_end_cells,
                            turn_no=state.turnNo,
                            reroute_active=reroute_active,
                            survival_endgame=survival_endgame,
                            max_expansions=1200,
                        )
                        if path and mouse.id not in self._blind_exit_mice:
                            path = self._apply_stagger_adjustment(
                                mouse=mouse,
                                path=path,
                                goal=goal,
                                goal_set=goal_set,
                                planned_ally_ends=planned_ally_ends,
                                blocked=mouse_blocked,
                                nav_penalties=nav_penalties,
                                reserved_end_cells=reserved_end_cells,
                                reserved_steps=reserved_steps,
                            )

            if turn_dir is not None and not path:
                if mouse.pos not in self.world.ball_danger_cells:
                    if turn_dir != mouse.facing:
                        commands[mouse.id] = CommandMouse(id=mouse.id, facing=turn_dir)
                        stationary_ally_cells.add(mouse.pos)
                        planned_ally_ends.append(mouse.pos)
                        reserved_end_cells.add(mouse.pos)
                        for step_idx in range(1, 8):
                            reserved_steps.add((step_idx, mouse.pos))
                        continue
                    elif mouse.pos not in reserved_end_cells:
                        commands[mouse.id] = CommandMouse(id=mouse.id)
                        stationary_ally_cells.add(mouse.pos)
                        planned_ally_ends.append(mouse.pos)
                        reserved_end_cells.add(mouse.pos)
                        for step_idx in range(1, 8):
                            reserved_steps.add((step_idx, mouse.pos))
                        continue

            path = self._enforce_fog_and_ring_safety(
                mouse,
                path,
                mouse_blocked,
                reserved_end_cells,
                allow_deep_fog=(mouse.id in self._blind_exit_mice),
            )
            while (
                len(path) >= 2
                and role == MouseRole.ESCORT
                and mouse.id not in self._blind_exit_mice
                and path[-1] not in self.world.walkable_cells
            ):
                path.pop()
            if not path:
                path = self._best_safe_step(
                    mouse,
                    mouse_blocked,
                    reserved_end_cells,
                    reserved_steps=reserved_steps,
                    prefer_toward=exit_pt,
                    enemies=state.enemy,
                    allow_unknown=False,
                )
            if not path:
                path = self._best_safe_step(
                    mouse,
                    mouse_blocked,
                    reserved_end_cells,
                    reserved_steps=reserved_steps,
                    prefer_toward=exit_pt,
                    enemies=state.enemy,
                    allow_unknown=True,
                )
            if not path:
                hard_blocked = set(convoy_blocked_base) | stationary_ally_cells | enemy_cells
                if mouse.id in self.world.left_spawn_mice:
                    hard_blocked |= self.world.spawn_cells | self.world.current_wave_spawn_cells
                hard_blocked.discard(mouse.pos)
                path = self._best_safe_step(
                    mouse,
                    hard_blocked,
                    reserved_end_cells,
                    reserved_steps=set(),
                    prefer_toward=exit_pt,
                    enemies=state.enemy,
                    allow_unknown=False,
                )
            if not path:
                hard_blocked = set(convoy_blocked_base) | stationary_ally_cells | enemy_cells
                if mouse.id in self.world.left_spawn_mice:
                    hard_blocked |= self.world.spawn_cells | self.world.current_wave_spawn_cells
                hard_blocked.discard(mouse.pos)
                path = self._best_safe_step(
                    mouse,
                    hard_blocked,
                    reserved_end_cells,
                    reserved_steps=set(),
                    prefer_toward=exit_pt,
                    enemies=state.enemy,
                    allow_unknown=True,
                )

            if path:
                self._reserve_mouse_path(
                    mouse.id, path, planned_paths, reserved_end_cells, reserved_steps
                )
                planned_ally_ends.append(path[-1])
                commands[mouse.id] = CommandMouse(
                    id=mouse.id,
                    path=[[p[0], p[1]] for p in path],
                )
            else:
                peek_dir = self._pick_combat_or_peek_facing(mouse, combat_enemies, mouse_blocked)
                if (
                    peek_dir
                    and peek_dir != mouse.facing
                    and mouse.pos not in self.world.ball_danger_cells
                ):
                    commands[mouse.id] = CommandMouse(id=mouse.id, facing=peek_dir)
                else:
                    commands[mouse.id] = CommandMouse(id=mouse.id)
                stationary_ally_cells.add(mouse.pos)
                planned_ally_ends.append(mouse.pos)
                reserved_end_cells.add(mouse.pos)

        self.world.record_sent_commands(planned_paths, state.turnNo)

        def _cmd_order_key(m: Mouse) -> tuple[int, int, str]:
            dc = assigned_dashes.get(m.id)
            if dc is not None and dc.enemy.equipment.armor > 0:
                return (0, dc.damage, m.id)
            return (1, phase7_order.get(m.id, 999), m.id)

        ordered_mice = sorted(
            (m for m in state.mice if m.id in commands),
            key=_cmd_order_key,
        )
        pos_to_mid = {m.pos: m.id for m in ordered_mice if commands[m.id].target is not None}
        for _ in range(len(ordered_mice)):
            moved_swap = False
            idx_map = {m.id: i for i, m in enumerate(ordered_mice)}
            for mid, cmd_m in commands.items():
                if cmd_m.target is not None and cmd_m.path and len(cmd_m.path) >= 2:
                    stop_c = (cmd_m.path[-2][0], cmd_m.path[-2][1])
                    dep_id = pos_to_mid.get(stop_c)
                    if dep_id is not None and dep_id != mid and idx_map[dep_id] > idx_map[mid]:
                        i_a, i_b = idx_map[mid], idx_map[dep_id]
                        dc_a = assigned_dashes.get(mid)
                        if dc_a is None or dc_a.enemy.equipment.armor == 0:
                            ordered_mice[i_a], ordered_mice[i_b] = ordered_mice[i_b], ordered_mice[i_a]
                            moved_swap = True
                            break
            if not moved_swap:
                break
        return CommandPlayer(
            roundId=state.roundId,
            turnNo=state.turnNo,
            mice=[commands[m.id] for m in ordered_mice],
        )

    def _plan_wolf_movement(
        self,
        mouse: Mouse,
        state: PlayerResponse,
        blocked: set[Coord],
        focus_plans: list[FocusTargetPlan],
        encircle_assign: Optional[EncircleAssignment],
        compass_lane: str,
        flanker_counts: dict[str, int],
        ring_enemies: list[EnemyMouse],
        pack_center: Coord,
        pack_spread: float,
        arc_offset: float,
        claimed_loot: set[Coord],
        reserved_end_cells: set[Coord],
        reserved_steps: set[tuple[int, Coord]],
        center: Optional[Coord],
        ring_r: Optional[float],
        doomed_enemy_ids: Optional[set[str]] = None,
        forced_march_active: bool = False,
        minority_flee: bool = False,
    ) -> tuple[list[Coord], Optional[str]]:
        mouse_forbidden = self.world.is_forbidden_labyrinth(mouse.pos)
        unv_cost = _unverified_step_cost(mouse)
        doomed_ids = doomed_enemy_ids or set()
        vuln_dists = [manhattan(mouse.pos, e.pos) for e in state.enemy if e.immunityTurns == 0]
        min_vuln_dist = min(vuln_dists) if vuln_dists else 999
        far_from_vuln = min_vuln_dist > 14

        # 1-turn-ahead kiting ranges for wounded (hp <= 50) or cooldown (dashCooldown > 0) mice vs cd <= 1 enemies
        needs_kite = mouse.hp <= 50 or mouse.dashCooldown > 0
        kite_danger_ranges: list[tuple[Coord, int]] = []
        kite_enemy_objs: list[EnemyMouse] = []
        if needs_kite:
            cd1_all = [
                e for e in state.enemy if e.id not in doomed_ids and e.immunityTurns == 0 and e.dashCooldown <= 1
            ]
            for e in cd1_all:
                e_range = 10 if e.equipment.boots > 0 else 8
                # Exception: guaranteed next-turn solo finish when healthy (> 50 HP), cd==1, enemy <= 50 HP on cd>=1
                can_finish_solo = (
                    mouse.hp > 50
                    and mouse.dashCooldown == 1
                    and e.hp <= 50
                    and (e.dashCooldown >= 1 or e.hp <= 20)
                    and sum(
                        1
                        for oe in cd1_all
                        if oe.id != e.id
                        and manhattan(mouse.pos, oe.pos) <= (10 if oe.equipment.boots > 0 else 8) + 2
                    )
                    == 0
                )
                if can_finish_solo:
                    continue
                kite_danger_ranges.append((e.pos, e_range))
                kite_enemy_objs.append(e)

        scan_walkable = (
            self.world.get_ring_walkable_cells()
            if not mouse_forbidden
            else self.world.walkable_cells
        )
        scan = local_bfs_scan(
            start=mouse.pos,
            walkable=scan_walkable,
            blocked=blocked,
            max_radius=12,
            max_nodes=280,
            verified_safe=self.world.verified_safe_cells,
            unverified_cost=unv_cost,
            teleport_links=self.world.teleport_links,
            dead_ends=self.world.dead_ends,
            dead_end_cost=35.0,
            reserved_steps=reserved_steps,
            reserved_ends=reserved_end_cells,
        )

        # Blind spawn room escape: when spawn pocket (< 25 cells) has enclosing walls, small <=5x5 span, no visible exit/loot, and exit lies in fog
        if mouse.id not in self.world.left_spawn_mice and len(scan.visited_order) < 25 and bool(self.world.walls):
            xs_scan = [c[0] for c in scan.visited_order]
            ys_scan = [c[1] for c in scan.visited_order]
            span_x = (max(xs_scan) - min(xs_scan)) if xs_scan else 0
            span_y = (max(ys_scan) - min(ys_scan)) if ys_scan else 0
            scan_set = set(scan.visited_order)
            has_visible_interest = any(
                c in self.world.coins or c in self.world.cheese or c in self.world.bags
                for c in scan_set
            ) or any(e.pos in scan_set for e in state.enemy)
            if span_x <= 5 and span_y <= 5 and not has_visible_interest:
                blind_path = self._plan_blind_spawn_exit(
                    mouse=mouse,
                    scan=scan,
                    blocked=blocked,
                    reserved_end_cells=reserved_end_cells,
                    reserved_steps=reserved_steps,
                    center=center,
                )
                if blind_path:
                    self.mouse_states[mouse.id] = MouseRole.SPAWN_EXIT
                    self._blind_exit_mice.add(mouse.id)
                    return blind_path, None

        # 0. Opportunistic outer-ring combat loot (bags/boots/armor/cheese <= 5 cells) when safe and not forced marching
        under_kite_danger = any(manhattan(mouse.pos, ep) <= er for ep, er in kite_danger_ranges)
        loot_path: Optional[list[Coord]] = None
        if not forced_march_active and not under_kite_danger:
            loot_path = self._plan_ring_opportunistic_loot(
                mouse=mouse,
                scan=scan,
                claimed_loot=claimed_loot,
                reserved_end_cells=reserved_end_cells,
                ring_enemies=ring_enemies,
                center=center,
                ring_r=ring_r,
                doomed_enemy_ids=doomed_ids,
                kite_danger_ranges=kite_danger_ranges,
            )
        if loot_path and len(loot_path) <= mouse.speed:
            claimed_loot.add(loot_path[-1])
            self.prev_targets[mouse.id] = loot_path[-1]
            return loot_path[: mouse.speed], None

        on_ring = self._mouse_on_ring_corridor(mouse, center, ring_r)
        if not on_ring:
            self.mouse_states[mouse.id] = MouseRole.SPAWN_EXIT
            exit_path = self._plan_spawn_exit(
                mouse, scan, reserved_end_cells, center, ring_r, blocked=blocked, reserved_steps=reserved_steps
            )
            if exit_path:
                return exit_path, None

        # 1. If inside forbidden labyrinth (< R_ring - 18), escape straight outward toward R_ring
        if mouse_forbidden and center is not None and ring_r is not None:
            self.mouse_states[mouse.id] = MouseRole.PACK_PATROL
            out_cands = [
                c
                for c in scan.visited_order
                if c != mouse.pos
                and c not in reserved_end_cells
                and (
                    not self.world.is_forbidden_labyrinth(c)
                    or ((c[0] - center[0]) ** 2 + (c[1] - center[1]) ** 2)
                    > ((mouse.pos[0] - center[0]) ** 2 + (mouse.pos[1] - center[1]) ** 2)
                )
            ]
            if out_cands:
                best_out = max(
                    out_cands,
                    key=lambda c: (
                        (0 if not self.world.is_forbidden_labyrinth(c) else -1000)
                        - abs(math.hypot(c[0] - center[0], c[1] - center[1]) - ring_r) * 3.0
                        + ((c[0] - center[0]) ** 2 + (c[1] - center[1]) ** 2) ** 0.5
                    ),
                )
                op = scan.reconstruct(best_out)
                if op:
                    return op[: mouse.speed], None

        # 2. Protect wounded (hp <= 50) & cooldown (cd > 0) wolves from cd <= 1 enemies within dash range
        fragile_wolf = mouse.hp <= 30 and mouse.equipment.armor == 0
        kite_margin = 2 if (minority_flee or mouse.hp <= 50) else 0
        nearby_dangerous = [
            e
            for e, (_, er) in zip(kite_enemy_objs, kite_danger_ranges)
            if manhattan(mouse.pos, e.pos) <= er + kite_margin
        ]
        if nearby_dangerous:
            self.mouse_states[mouse.id] = MouseRole.SUPPORT_BACKLINE
            retreat_path = self._plan_support_kite(
                mouse=mouse,
                scan=scan,
                dangerous_enemies=nearby_dangerous,
                danger_ranges=kite_danger_ranges,
                pack_center=pack_center,
                reserved_end_cells=reserved_end_cells,
                center=center,
                ring_r=ring_r,
            )
            if retreat_path:
                return retreat_path, None

        # 3. Remaining close ring loot (<= 5 steps)
        if loot_path:
            claimed_loot.add(loot_path[-1])
            self.prev_targets[mouse.id] = loot_path[-1]
            return loot_path[: mouse.speed], None

        strayed_from_pack = len(state.mice) >= 2 and manhattan(mouse.pos, pack_center) > 11
        skip_offensive_chase = (
            fragile_wolf
            or forced_march_active
            or strayed_from_pack
            or minority_flee
            or (
                needs_kite
                and (mouse.hp <= 50 or mouse.dashCooldown >= 2)
                and any(manhattan(mouse.pos, ep) <= er + 2 for ep, er in kite_danger_ranges)
            )
        )

        # 4. Pincer ENCIRCLE -> Backstab Setup & Focus Fire Intercept (skip if fleeing/kiting/forced march/strayed)
        if encircle_assign is not None and not skip_offensive_chase:
            self.mouse_states[mouse.id] = MouseRole.FLANKER
            flanker_counts[encircle_assign.enemy.id] = (
                flanker_counts.get(encircle_assign.enemy.id, 0) + 1
            )
            enc_path, enc_turn = self._plan_encircle_move_or_turn(
                mouse=mouse,
                assign=encircle_assign,
                scan=scan,
                scan_walkable=scan_walkable,
                blocked=blocked,
                reserved_end_cells=reserved_end_cells,
                reserved_steps=reserved_steps,
                unv_cost=unv_cost,
                far_from_vuln=far_from_vuln,
                kite_danger_ranges=kite_danger_ranges,
            )
            if enc_path:
                return enc_path, None
            if enc_turn is not None:
                return [], enc_turn

        if focus_plans and not skip_offensive_chase:
            target_plan = focus_plans[0]
            if len(focus_plans) >= 2 and flanker_counts.get(target_plan.enemy.id, 0) >= 4:
                alt = min(
                    focus_plans[1 : min(4, len(focus_plans))],
                    key=lambda p: (
                        p.enemy.immunityTurns > 2,
                        manhattan(mouse.pos, p.enemy.pos) - (3 if p.enemy.hp <= 50 else 0),
                    ),
                )
                if alt.enemy.immunityTurns <= 2 and manhattan(mouse.pos, alt.enemy.pos) <= 24:
                    target_plan = alt

            enemy = target_plan.enemy
            dist_e = manhattan(mouse.pos, enemy.pos)
            should_intercept = (
                dist_e <= 24
                or (
                    not target_plan.guaranteed_kill
                    and dist_e <= 40
                    and (enemy.immunityTurns <= 2 or dist_e <= 12)
                )
            )
            max_pack_slack = 8.0 + 0.4 * len(state.mice)
            lone_vanguard = len(state.mice) >= 3 and arc_offset > max_pack_slack and dist_e > 12
            outnumbered_at_target = (
                enemy.hp > 50
                and target_plan.nearby_ready_enemies >= max(2, len(state.mice))
                and enemy.dashCooldown == 0
            )
            if should_intercept and not lone_vanguard and not outnumbered_at_target:
                flanker_counts[enemy.id] = flanker_counts.get(enemy.id, 0) + 1
                self.mouse_states[mouse.id] = MouseRole.FLANKER

                aligned_path, offensive_turn = self._plan_backstab_setup_or_turn(
                    mouse=mouse,
                    plan=target_plan,
                    scan=scan,
                    scan_walkable=scan_walkable,
                    blocked=blocked,
                    reserved_end_cells=reserved_end_cells,
                    reserved_steps=reserved_steps,
                    unv_cost=unv_cost,
                    far_from_vuln=far_from_vuln,
                    kite_danger_ranges=kite_danger_ranges,
                )
                if aligned_path:
                    return aligned_path, None
                if offensive_turn is not None:
                    return [], offensive_turn

        # 5. Compass Formation Pack Cohesion & Perimeter Patrol along outer ring R_ring in pack_dir
        self.mouse_states[mouse.id] = MouseRole.PACK_PATROL
        return (
            self._plan_ring_pack_patrol(
                mouse=mouse,
                scan=scan,
                scan_walkable=scan_walkable,
                blocked=blocked,
                pack_center=pack_center,
                pack_spread=pack_spread,
                arc_offset=arc_offset,
                compass_lane=compass_lane,
                n_active_mice=len(state.mice),
                reserved_end_cells=reserved_end_cells,
                reserved_steps=reserved_steps,
                unv_cost=unv_cost,
                center=center,
                ring_r=ring_r,
                forced_march_active=forced_march_active or minority_flee,
                far_from_vuln=far_from_vuln,
                kite_danger_ranges=kite_danger_ranges,
            ),
            None,
        )

    def _plan_backstab_setup_or_turn(
        self,
        mouse: Mouse,
        plan: FocusTargetPlan,
        scan: LocalScanResult,
        scan_walkable: set[Coord],
        blocked: set[Coord],
        reserved_end_cells: set[Coord],
        reserved_steps: set[tuple[int, Coord]],
        unv_cost: float,
        far_from_vuln: bool = False,
        kite_danger_ranges: Optional[list[tuple[Coord, int]]] = None,
    ) -> tuple[Optional[list[Coord]], Optional[str]]:
        """Position behind enemy with final step aligned to enemy.facing (50-HP setup) or turn in place."""
        enemy = plan.enemy
        aim_now = enemy.pos
        aim_pred = plan.predicted_pos
        e_fx, e_fy = dir_vec(enemy.facing, self.world.y_up_sign)
        max_dash = mouse.dash_range
        ball_danger = self.world.ball_danger_cells
        ball_edges = self.world.ball_danger_edges
        k_ranges = kite_danger_ranges or []

        def _is_kite_unsafe(c: Coord) -> bool:
            return any(manhattan(c, ep) <= er for ep, er in k_ranges)

        # Pass A: Search `scan` for aligned backstab setup ONLY when close enough (<= 14) to need facing align
        best_aligned_score = -1e9
        best_aligned_path: Optional[list[Coord]] = None

        if not far_from_vuln:
            for u, d in scan.dist.items():
                if d > mouse.speed - 1:
                    continue
                landing = (u[0] + e_fx, u[1] + e_fy)
                if (
                    landing == aim_now
                    or landing == mouse.pos
                    or landing in blocked
                    or landing in reserved_end_cells
                    or landing not in scan_walkable
                    or landing in ball_danger
                    or (u, landing) in ball_edges
                    or self.world.is_forbidden_labyrinth(landing)
                    or _is_kite_unsafe(landing)
                ):
                    continue
                if (d + 1, landing) in reserved_steps:
                    continue

                # Backstab geometry relative to both enemy.pos and predicted Phase-7 position
                back_now = (aim_now[0] - landing[0]) * e_fx + (aim_now[1] - landing[1]) * e_fy
                lat_now = abs((aim_now[0] - landing[0]) * e_fy - (aim_now[1] - landing[1]) * e_fx)
                back_pred = (aim_pred[0] - landing[0]) * e_fx + (aim_pred[1] - landing[1]) * e_fy
                lat_pred = abs((aim_pred[0] - landing[0]) * e_fy - (aim_pred[1] - landing[1]) * e_fx)

                # Must remain behind or beside within dash reach (avoid overshooting ahead of target)
                if back_now < 0 and back_pred < 0:
                    continue
                stop_now = (aim_now[0] - e_fx, aim_now[1] - e_fy)
                stop_pred = (aim_pred[0] - e_fx, aim_pred[1] - e_fy)
                if (
                    manhattan(landing, stop_now) > max_dash
                    and manhattan(landing, stop_pred) > max_dash
                ):
                    continue

                sc = 120.0
                if 1 <= back_now <= max_dash - 1 and lat_now <= 1:
                    sc += 55.0 - lat_now * 14.0 - back_now * 2.5
                elif 1 <= back_pred <= max_dash and lat_pred <= 1:
                    sc += 42.0 - lat_pred * 12.0 - back_pred * 2.0
                else:
                    sc -= (abs(back_pred - 2) * 3.5 + lat_pred * 9.0)

                if landing in self.world.verified_safe_cells:
                    sc += 10.0
                elif landing not in self.world.verified_safe_cells:
                    sc -= unv_cost
                if u != mouse.pos:
                    p_u = scan.reconstruct(u)
                    if not p_u:
                        continue
                    if landing in p_u:
                        sc -= 12.0
                    cand_path = p_u + [landing]
                else:
                    cand_path = [landing]

                sc -= scan.cost.get(u, float(d)) * 0.5
                if sc > best_aligned_score:
                    best_aligned_score = sc
                    best_aligned_path = cand_path

        if best_aligned_path is not None:
            self.prev_targets[mouse.id] = best_aligned_path[-1]
            return best_aligned_path[: mouse.speed], None

        # Pass B: Offensive in-place facing turn if already within <= 8 steps, dash ready, seenBy OK
        dist_now = manhattan(mouse.pos, aim_now)
        if (
            not far_from_vuln
            and not _is_kite_unsafe(mouse.pos)
            and mouse.dashCooldown == 0
            and enemy.immunityTurns <= 1
            and mouse.id in enemy.seenBy
            and dist_now <= min(8, max_dash)
            and mouse.pos not in ball_danger
            and (mouse.hp > 50 or enemy.hp <= 50 or enemy.dashCooldown > 0)
            and plan.nearby_ready_enemies <= 1
        ):
            is_afk_or_close = self.world.enemy_afk_turns.get(enemy.id, 0) >= 1 or dist_now <= 3
            best_turn: Optional[str] = None
            best_turn_sc = -1.0
            for cand_f in (enemy.facing, _best_toward_dir(mouse.pos, aim_now, self.world.y_up_sign)):
                if not cand_f or cand_f == mouse.facing:
                    continue
                fx, fy = dir_vec(cand_f, self.world.y_up_sign)
                stop_c = (aim_now[0] - fx, aim_now[1] - fy)
                if (
                    stop_c in blocked
                    or (stop_c != mouse.pos and stop_c not in self.world.walkable_cells)
                    or manhattan(mouse.pos, stop_c) > max_dash
                ):
                    continue
                # Only stay still to turn if either enemy is close/AFK OR we are well behind enemy so 50-HP stays in reach
                back_dist = (aim_now[0] - mouse.pos[0]) * e_fx + (aim_now[1] - mouse.pos[1]) * e_fy
                if not is_afk_or_close and not (
                    cand_f == enemy.facing and 0 <= back_dist <= max_dash - 4
                ):
                    continue
                tsc = float(_strike_damage_facings(cand_f, enemy.facing)) - manhattan(mouse.pos, stop_c) * 1.5
                if tsc > best_turn_sc:
                    best_turn_sc = tsc
                    best_turn = cand_f
            if best_turn is not None:
                return None, best_turn

        # Pass C: General pursuit toward rear/flank staging cells around predicted ring position
        back_cell = (aim_pred[0] - e_fx, aim_pred[1] - e_fy)
        deep_back = (aim_pred[0] - 2 * e_fx, aim_pred[1] - 2 * e_fy)
        side_cells = [(aim_pred[0] - e_fy, aim_pred[1] + e_fx), (aim_pred[0] + e_fy, aim_pred[1] - e_fx)]
        front_cell = (aim_pred[0] + e_fx, aim_pred[1] + e_fy)

        desired_spots: list[Coord] = []
        for spot in [back_cell, deep_back, *side_cells, front_cell]:
            if (
                spot != aim_pred
                and spot != aim_now
                and spot not in blocked
                and spot not in reserved_end_cells
                and spot in self.world.walkable_cells
                and not self.world.is_forbidden_labyrinth(spot)
                and not _is_kite_unsafe(spot)
            ):
                desired_spots.append(spot)

        for target_spot in desired_spots:
            if target_spot == mouse.pos:
                continue
            if target_spot in scan.dist:
                p = scan.reconstruct(target_spot)
                if p:
                    ep = p[: mouse.speed][-1]
                    if not _is_kite_unsafe(ep) and (not far_from_vuln or len(p) >= mouse.speed):
                        self.prev_targets[mouse.id] = target_spot
                        return p[: mouse.speed], None

        goals = desired_spots[:4] if desired_spots else (
            [aim_pred] if not self.world.is_forbidden_labyrinth(aim_pred) else []
        )
        if goals:
            cand = self._astar_ring_path(
                mouse=mouse,
                goals=goals,
                blocked=blocked,
                reserved_steps=reserved_steps,
                reserved_end_cells=reserved_end_cells,
                unv_cost=unv_cost,
                max_expansions=500,
            )
            if cand:
                sliced = cand[: mouse.speed]
                if not _is_kite_unsafe(sliced[-1]) and (not far_from_vuln or len(sliced) == mouse.speed):
                    self.prev_targets[mouse.id] = sliced[-1]
                    return sliced, None

        best_c: Optional[Coord] = None
        best_sc = -1e9
        for c, d in scan.dist.items():
            if d == 0 or c in reserved_end_cells or c == aim_now or self.world.is_forbidden_labyrinth(c):
                continue
            if _is_kite_unsafe(c):
                continue
            sc = -manhattan(c, back_cell) * 3.0 - scan.cost.get(c, float(d)) * 0.4 + min(d, mouse.speed) * (6.0 if far_from_vuln else 0.5)
            if sc > best_sc:
                best_sc = sc
                best_c = c
        if best_c is None:
            return None, None
        p = scan.reconstruct(best_c)
        return (p[: mouse.speed] if p else None), None

    def _plan_blind_spawn_exit(
        self,
        mouse: Mouse,
        scan: LocalScanResult,
        blocked: set[Coord],
        reserved_end_cells: set[Coord],
        reserved_steps: set[tuple[int, Coord]],
        center: Optional[Coord],
    ) -> Optional[list[Coord]]:
        """Escape blind/inward-facing spawn room by stepping into unknown boundary cells toward center."""
        goal_pt = center
        if goal_pt is None and self.world.map_size is not None:
            goal_pt = (self.world.map_size[0] // 2, self.world.map_size[1] // 2)
        walls = self.world.walls | self.world.border_cells | self.world.blocked_spawn_cells
        known = self.world.known_cells
        map_sz = self.world.map_size
        bounds_ok = (lambda pt: (0 <= pt[0] < map_sz[0] and 0 <= pt[1] < map_sz[1])) if map_sz else (lambda pt: True)

        if goal_pt is None and walls:
            wx = sum(w[0] for w in walls) / len(walls)
            wy = sum(w[1] for w in walls) / len(walls)
            goal_pt = (int(round(mouse.pos[0] + (mouse.pos[0] - wx) * 10)), int(round(mouse.pos[1] + (mouse.pos[1] - wy) * 10)))

        boundary_cands: list[tuple[tuple[int, int, int, int, int], Coord, Coord]] = []
        search_nodes = [mouse.pos] + [c for c in scan.visited_order if c != mouse.pos]
        for u in search_nodes:
            d_u = 0 if u == mouse.pos else scan.dist.get(u, 999)
            if d_u >= mouse.speed:
                continue
            for dx, dy in ORTHO_DIRS:
                step1 = (u[0] + dx, u[1] + dy)
                if (
                    not bounds_ok(step1)
                    or step1 in known
                    or step1 in walls
                    or step1 in blocked
                    or step1 in self.world.known_traps
                    or step1 in self.world.known_teleports
                    or self.world.is_forbidden_labyrinth(step1)
                    or (d_u + 1, step1) in reserved_steps
                ):
                    continue
                gain = (
                    (manhattan(u, goal_pt) - manhattan(step1, goal_pt))
                    if goal_pt is not None
                    else 0
                )
                toward_pen = 0 if gain > 0 else (1 if gain == 0 else 2)
                lane_pen = 0 if (u == mouse.pos or step1[0] == mouse.pos[0] or step1[1] == mouse.pos[1]) else 1
                dist_goal = manhattan(step1, goal_pt) if goal_pt is not None else 0
                boundary_cands.append(((toward_pen, d_u, lane_pen, dist_goal, abs(step1[0] - mouse.pos[0])), u, step1))

        boundary_cands.sort(key=lambda item: item[0])
        for _, u, step1 in boundary_cands:
            dx, dy = step1[0] - u[0], step1[1] - u[1]
            prefix = [] if u == mouse.pos else scan.reconstruct(u)
            if u != mouse.pos and not prefix:
                continue
            full_path = list(prefix)
            cur = u
            while len(full_path) < mouse.speed:
                nxt = (cur[0] + dx, cur[1] + dy)
                if (
                    not bounds_ok(nxt)
                    or nxt in walls
                    or nxt in blocked
                    or nxt in self.world.known_traps
                    or nxt in self.world.known_teleports
                    or self.world.is_forbidden_labyrinth(nxt)
                    or (len(full_path) + 1, nxt) in reserved_steps
                ):
                    break
                full_path.append(nxt)
                cur = nxt
            while full_path and full_path[-1] in reserved_end_cells:
                full_path.pop()
            if full_path:
                return full_path[: mouse.speed]
        return None

    def _plan_spawn_exit(
        self,
        mouse: Mouse,
        scan: LocalScanResult,
        reserved_end_cells: set[Coord],
        center: Optional[Coord],
        ring_r: Optional[float],
        blocked: Optional[set[Coord]] = None,
        reserved_steps: Optional[set[tuple[int, Coord]]] = None,
    ) -> Optional[list[Coord]]:
        spawn_origin = self.world.mouse_spawn_pos.get(mouse.id, mouse.pos)
        cur_spawn_dist = manhattan(spawn_origin, mouse.pos)
        cands = [
            c
            for c in scan.visited_order
            if c != mouse.pos
            and c not in reserved_end_cells
            and c not in self.world.spawn_cells
            and c not in self.world.current_wave_spawn_cells
            and not self.world.is_forbidden_labyrinth(c)
            and manhattan(spawn_origin, c) >= cur_spawn_dist
        ]
        if not cands:
            cands = [
                c
                for c in scan.visited_order
                if c != mouse.pos
                and c not in reserved_end_cells
                and not self.world.is_forbidden_labyrinth(c)
                and manhattan(spawn_origin, c) > cur_spawn_dist
            ]
        if not cands:
            if bool(self.world.walls):
                blind = self._plan_blind_spawn_exit(
                    mouse=mouse,
                    scan=scan,
                    blocked=blocked or set(),
                    reserved_end_cells=reserved_end_cells,
                    reserved_steps=reserved_steps or set(),
                    center=center,
                )
                if blind:
                    self._blind_exit_mice.add(mouse.id)
                    return blind
            return None

        if center is not None and ring_r is not None:
            cx, cy = center
            best = min(
                cands,
                key=lambda c: (
                    abs(math.hypot(c[0] - cx, c[1] - cy) - ring_r) * 3.0
                    - manhattan(spawn_origin, c) * 1.4
                    + scan.dist[c] * 0.4
                    + (20.0 if c in self.world.dead_ends else 0.0)
                ),
            )
        else:
            best = max(cands, key=lambda c: manhattan(spawn_origin, c) - scan.dist[c] * 0.3)
        p = scan.reconstruct(best)
        return p[: mouse.speed] if p else None

    def _plan_support_kite(
        self,
        mouse: Mouse,
        scan: LocalScanResult,
        dangerous_enemies: list[EnemyMouse],
        pack_center: Coord,
        reserved_end_cells: set[Coord],
        center: Optional[Coord],
        ring_r: Optional[float],
        danger_ranges: Optional[list[tuple[Coord, int]]] = None,
        convoy_retreat_target: Optional[Coord] = None,
    ) -> Optional[list[Coord]]:
        best_c: Optional[Coord] = None
        best_score = -1e9
        cx, cy = center if center is not None else mouse.pos
        d_ranges = danger_ranges or [
            (e.pos, (10 if e.equipment.boots > 0 else 8) + (3 if e.pocket.cheese > 0 else 0))
            for e in dangerous_enemies
        ]
        cur_min_ed = min(manhattan(mouse.pos, ep) for ep, _ in d_ranges)
        pack_in_danger = any(manhattan(pack_center, ep) <= er for ep, er in d_ranges)
        tangent_dir, _, _ = self._local_compass_axes(mouse.pos, center) if center else ("right", "up", "down")
        tvx, tvy = dir_vec(tangent_dir, self.world.y_up_sign)
        for c, d in scan.dist.items():
            if d == 0 or d > mouse.speed or c in reserved_end_cells:
                continue
            if self.world.is_forbidden_labyrinth(c):
                continue
            cleared = sum(1 for ep, er in d_ranges if manhattan(c, ep) > er)
            all_clear = cleared == len(d_ranges)
            min_ed = min(manhattan(c, ep) for ep, _ in d_ranges)
            avg_ed = sum(manhattan(c, ep) for ep, _ in d_ranges) / len(d_ranges)
            if convoy_retreat_target is not None:
                retreat_d = 0 if pack_in_danger else manhattan(c, convoy_retreat_target)
                stride_bonus = d * 9.0 if (min_ed > cur_min_ed or all_clear) else d * 2.0
                sc = (
                    (240.0 if all_clear else cleared * 55.0)
                    + min(min_ed, 20) * 18.0
                    + avg_ed * 4.5
                    + stride_bonus
                    - retreat_d * 1.6
                    - scan.cost.get(c, float(d)) * 0.8
                )
            else:
                radial_err = (
                    abs(math.hypot(c[0] - cx, c[1] - cy) - ring_r) if (center and ring_r) else 0.0
                )
                pack_d = 0 if pack_in_danger else manhattan(c, pack_center)
                tan_prog = (c[0] - mouse.pos[0]) * tvx + (c[1] - mouse.pos[1]) * tvy
                stride_bonus = d * 6.0 if (min_ed > cur_min_ed or all_clear) else 0.0
                sc = (
                    (220.0 if all_clear else cleared * 48.0)
                    + min(min_ed, 18) * 16.0
                    + avg_ed * 4.0
                    + stride_bonus
                    + max(0, tan_prog) * 2.5
                    - pack_d * 1.4
                    - radial_err * 3.5
                    - scan.cost.get(c, float(d)) * 0.6
                )
            if sc > best_score:
                best_score = sc
                best_c = c
        if best_c is None:
            return None
        p = scan.reconstruct(best_c)
        return p[: mouse.speed] if p else None

    def _plan_ring_opportunistic_loot(
        self,
        mouse: Mouse,
        scan: LocalScanResult,
        claimed_loot: set[Coord],
        reserved_end_cells: set[Coord],
        ring_enemies: list[EnemyMouse],
        center: Optional[Coord],
        ring_r: Optional[float],
        doomed_enemy_ids: Optional[set[str]] = None,
        kite_danger_ranges: Optional[list[tuple[Coord, int]]] = None,
    ) -> Optional[list[Coord]]:
        """Pick up cheese (<= 5 steps) or bags (<= 3 steps) on the outer ring, ending strictly on item cell."""
        if self.world.is_forbidden_labyrinth(mouse.pos) or mouse.pos in self.world.ball_danger_cells:
            return None
        fragile = mouse.hp <= 50 and mouse.equipment.cap == 0
        need_cheese = mouse.pocket.cheese < mouse.max_cheese and (
            mouse.hp < 95 or mouse.pocket.cheese <= 1
        )
        need_boots = mouse.equipment.boots == 0
        need_armor = mouse.equipment.armor == 0
        need_cap = mouse.equipment.cap == 0
        if not (need_cheese or need_boots or need_armor or need_cap):
            return None

        doomed_ids = doomed_enemy_ids or set()
        k_ranges = kite_danger_ranges or []
        cur_turn = self.world.last_update_turn
        bag_max_detour = min(3, mouse.speed)
        cheese_max_detour = min(5, mouse.speed)
        cx, cy = center if center is not None else mouse.pos
        enemy_set = {e.pos for e in ring_enemies}
        live_threats = [
            (e.pos, 10 if e.equipment.boots > 0 else 8, e.dashCooldown)
            for e in ring_enemies
            if e.id not in doomed_ids and e.immunityTurns == 0
        ]
        if any(cd == 0 and manhattan(mouse.pos, ep) <= er for ep, er, cd in live_threats):
            return None

        best_c: Optional[Coord] = None
        best_score = 0.0

        def _eval_cand(c: Coord, val: float, detour_cap: int) -> None:
            nonlocal best_c, best_score
            if (
                c in claimed_loot
                or c in reserved_end_cells
                or c in enemy_set
                or c in self.world.ball_danger_cells
            ):
                return
            d = scan.dist.get(c)
            if d is None or d == 0 or d > detour_cap:
                return
            if self.world.is_forbidden_labyrinth(c):
                return
            if ring_r is not None and center is not None:
                if abs(math.hypot(c[0] - cx, c[1] - cy) - ring_r) > 5.0:
                    return
            if fragile and c not in self.world.verified_safe_cells:
                return
            if any(manhattan(c, ep) <= er for ep, er in k_ranges):
                return
            if any(cd == 0 and manhattan(c, ep) <= er for ep, er, cd in live_threats):
                return
            sc = val - scan.cost.get(c, float(d)) * 2.5
            if sc > best_score:
                best_score = sc
                best_c = c

        if need_cheese:
            for p in self.world.cheese:
                _eval_cand(p, 42.0 if mouse.hp < 85 else 28.0, cheese_max_detour)
        for p, bag in self.world.bags.items():
            if p not in self.world.verified_safe_cells and fragile:
                continue
            if self.world.ignored_bags.get(p, -1) > cur_turn:
                continue
            if self.world.ignored_bags_by_mouse.get((mouse.id, p), -1) > cur_turn:
                continue
            bval = 0.0
            if need_boots and bag.boots > 0:
                bval += 48.0
            if need_armor and bag.armor > 0:
                bval += 44.0
            if need_cheese and bag.cheese > 0:
                bval += 38.0
            if need_cap and bag.cap > 0:
                bval += 24.0
            is_mystery_bag = (
                bag.coins == 0
                and bag.cheese == 0
                and bag.armor == 0
                and bag.belt == 0
                and bag.boots == 0
                and bag.cap == 0
            )
            if is_mystery_bag and self.world.checked_mystery_bags.get(p, -1) <= cur_turn:
                if need_boots or need_armor or need_cheese:
                    bval += 36.0
            if bval > 0.0:
                _eval_cand(p, bval, bag_max_detour)

        if best_c is None:
            return None
        p = scan.reconstruct(best_c)
        if not p or len(p) > mouse.speed or p[-1] != best_c:
            return None
        return p

    def _local_compass_axes(self, pos: Coord, center: Coord) -> tuple[str, str, str]:
        """Return (tangent_dir, inward_dir, outward_dir) at ring position `pos`."""
        vx = pos[0] - center[0]
        vy = pos[1] - center[1]
        pdir = self.pack_dir if self.pack_dir != 0 else 1
        tx = -vy * pdir
        ty = vx * pdir
        y_sign = self.world.y_up_sign
        if abs(tx) >= abs(ty):
            tangent_dir = "right" if tx >= 0 else "left"
            inward_dy = 1 if (center[1] - pos[1]) >= 0 else -1
            inward_dir = vec_to_facing(0, inward_dy, y_sign) or "up"
        else:
            tangent_dir = vec_to_facing(0, 1 if ty >= 0 else -1, y_sign) or "up"
            inward_dx = 1 if (center[0] - pos[0]) >= 0 else -1
            inward_dir = "right" if inward_dx > 0 else "left"
        return tangent_dir, inward_dir, opposite_facing(inward_dir)

    def _compute_compass_lanes(
        self,
        mice: list[Mouse],
        center: Optional[Coord],
        ring_r: Optional[float],
    ) -> dict[str, str]:
        """Distribute mice deterministically across Compass lanes: ~40% CENTER, ~30% OUTER, ~30% INNER."""
        ordered = sorted(mice, key=lambda m: m.id)
        n = len(ordered)
        lanes: dict[str, str] = {}
        if n <= 1:
            for m in ordered:
                lanes[m.id] = "CENTER"
            return lanes
        if n == 2:
            lanes[ordered[0].id] = "CENTER"
            lanes[ordered[1].id] = "OUTER"
            return lanes
        n_center = max(1, int(round(n * 0.4)))
        rem = n - n_center
        n_outer = (rem + 1) // 2
        for idx, m in enumerate(ordered):
            if idx < n_center:
                lanes[m.id] = "CENTER"
            elif idx < n_center + n_outer:
                lanes[m.id] = "OUTER"
            else:
                lanes[m.id] = "INNER"
        return lanes

    def _has_clear_los(self, src: Coord, dst: Coord) -> bool:
        """Approximate corridor visibility check against known static walls (max <= 20 cells)."""
        walls = self.world.walls | self.world.border_cells | self.world.blocked_spawn_cells
        x0, y0 = src
        x1, y1 = dst
        steps = max(abs(x1 - x0), abs(y1 - y0))
        if steps <= 1:
            return True
        if steps > 24:
            return False
        for k in range(1, steps):
            t = k / steps
            px = int(round(x0 + (x1 - x0) * t))
            py = int(round(y0 + (y1 - y0) * t))
            if (px, py) in walls:
                return False
        return True

    def _assign_encircle_slots(
        self,
        remaining_mice: list[Mouse],
        live_focus_plans: list[FocusTargetPlan],
        blocked_static: set[Coord],
        center: Optional[Coord],
        ring_r: Optional[float],
    ) -> dict[str, EncircleAssignment]:
        """Assign 3-4 ready wolves to distinct surround sides around predicted ring target (ENCIRCLE)."""
        if not live_focus_plans or not remaining_mice:
            return {}

        # Choose nearest non-doomed target within ring pincer radius (1..16 cells) with immunityTurns <= 2
        target_plan: Optional[FocusTargetPlan] = None
        best_sc = -1e9
        for p in live_focus_plans:
            e = p.enemy
            if e.immunityTurns > 2 or self.world.is_forbidden_labyrinth(e.pos):
                continue
            close_ready = sum(
                1
                for m in remaining_mice
                if m.dashCooldown <= 1
                and not (m.hp <= 30 and m.equipment.armor == 0)
                and manhattan(m.pos, e.pos) <= 16
            )
            if close_ready == 0:
                continue
            sc = p.score + close_ready * 65.0
            if sc > best_sc:
                best_sc = sc
                target_plan = p

        if target_plan is None:
            return {}

        enemy = target_plan.enemy
        pred_pos = target_plan.predicted_pos
        if self.world.is_forbidden_labyrinth(pred_pos):
            pred_pos = enemy.pos

        eligible = [
            m
            for m in remaining_mice
            if m.dashCooldown <= 1
            and not (m.hp <= 30 and m.equipment.armor == 0)
            and manhattan(m.pos, enemy.pos) <= 16
            and self._mouse_on_ring_corridor(m, center, ring_r)
        ]
        if not eligible:
            return {}
        if len(eligible) == 1 and enemy.hp > 50 and target_plan.nearby_ready_enemies > 0:
            return {}

        eligible.sort(key=lambda m: (manhattan(m.pos, pred_pos), -m.speed, -m.hp))
        wolves = eligible[:4]

        y_sign = self.world.y_up_sign
        ball_danger = self.world.ball_danger_cells
        walkable = self.world.walkable_cells
        slot_defs: list[tuple[str, str, int, Coord]] = []
        for s_name, s_dmg in (("back", 50), ("side_1", 30), ("side_2", 30), ("front", 20)):
            n_fac = slot_required_facing(s_name, enemy.facing, y_sign)
            nfx, nfy = dir_vec(n_fac, y_sign)
            scell = (pred_pos[0] - nfx, pred_pos[1] - nfy)
            if (
                scell in blocked_static
                or scell in ball_danger
                or self.world.is_forbidden_labyrinth(scell)
                or (walkable and scell not in walkable and scell in self.world.known_cells)
            ):
                continue
            slot_defs.append((s_name, n_fac, s_dmg, scell))

        if not slot_defs:
            return {}

        k = min(len(wolves), len(slot_defs))
        slot_pool = slot_defs[: min(4, len(slot_defs))]

        def _pair_score(m: Mouse, s_name: str, n_fac: str, s_dmg: int, scell: Coord) -> float:
            reach_cap = 9 if m.equipment.boots > 0 else 7
            nfx, nfy = dir_vec(n_fac, y_sign)
            # Ideal approach staging cell sits 1-3 steps behind stop_cell looking toward pred_pos
            stage_d = manhattan(m.pos, scell)
            on_right_side = ((pred_pos[0] - m.pos[0]) * nfx + (pred_pos[1] - m.pos[1]) * nfy) >= 1
            turns_reach_bonus = 95.0 if stage_d <= m.speed + reach_cap else 0.0
            in_reach_now = 45.0 if (stage_d <= reach_cap and on_right_side) else 0.0
            facing_match = 30.0 if m.facing == n_fac else 0.0
            return (
                s_dmg * 1.4
                + turns_reach_bonus
                + in_reach_now
                + facing_match
                - stage_d * 4.5
                + (15.0 if s_name == "back" else 0.0)
            )

        best_total = -1e9
        best_assign: dict[str, EncircleAssignment] = {}
        wolf_combs = list(itertools.combinations(wolves, k))
        slot_perms = list(itertools.permutations(slot_pool, k))

        for w_sub in wolf_combs[:6]:
            for s_perm in slot_perms:
                tot = 0.0
                for m, (s_name, n_fac, s_dmg, scell) in zip(w_sub, s_perm):
                    tot += _pair_score(m, s_name, n_fac, s_dmg, scell)
                if tot > best_total:
                    best_total = tot
                    best_assign = {
                        m.id: EncircleAssignment(
                            mouse_id=m.id,
                            enemy=enemy,
                            pred_pos=pred_pos,
                            slot_name=s_name,
                            needed_facing=n_fac,
                            stop_cell=scell,
                        )
                        for m, (s_name, n_fac, _, scell) in zip(w_sub, s_perm)
                    }
        return best_assign

    def _plan_encircle_move_or_turn(
        self,
        mouse: Mouse,
        assign: EncircleAssignment,
        scan: LocalScanResult,
        scan_walkable: set[Coord],
        blocked: set[Coord],
        reserved_end_cells: set[Coord],
        reserved_steps: set[tuple[int, Coord]],
        unv_cost: float,
        far_from_vuln: bool = False,
        kite_danger_ranges: Optional[list[tuple[Coord, int]]] = None,
    ) -> tuple[Optional[list[Coord]], Optional[str]]:
        """Move onto assigned surround side <= 7 (9 boots) of stop_cell ending with needed_facing & LoS."""
        y_sign = self.world.y_up_sign
        n_fac = assign.needed_facing
        nfx, nfy = dir_vec(n_fac, y_sign)
        pred_pos = assign.pred_pos
        stop_cell = assign.stop_cell
        aim_now = assign.enemy.pos
        reach_cap = 9 if mouse.equipment.boots > 0 else 7
        ball_danger = self.world.ball_danger_cells
        ball_edges = self.world.ball_danger_edges
        k_ranges = kite_danger_ranges or []

        def _is_kite_unsafe(c: Coord) -> bool:
            return any(manhattan(c, ep) <= er for ep, er in k_ranges)

        best_score = -1e9
        best_path: Optional[list[Coord]] = None

        if not far_from_vuln:
            for u, d in scan.dist.items():
                if d > mouse.speed - 1:
                    continue
                landing = (u[0] + nfx, u[1] + nfy)
                if (
                    landing == aim_now
                    or landing == pred_pos
                    or landing == mouse.pos
                    or landing in blocked
                    or landing in reserved_end_cells
                    or landing not in scan_walkable
                    or landing in ball_danger
                    or (u, landing) in ball_edges
                    or self.world.is_forbidden_labyrinth(landing)
                    or _is_kite_unsafe(landing)
                ):
                    continue
                if (d + 1, landing) in reserved_steps:
                    continue

                fwd_proj = (pred_pos[0] - landing[0]) * nfx + (pred_pos[1] - landing[1]) * nfy
                if fwd_proj < 1:
                    continue
                dist_to_stop = manhattan(landing, stop_cell)
                if dist_to_stop > reach_cap + 2:
                    continue
                if not self._has_clear_los(landing, pred_pos):
                    continue

                lat = abs((pred_pos[0] - landing[0]) * nfy - (pred_pos[1] - landing[1]) * nfx)
                in_strict_reach = dist_to_stop <= reach_cap
                sc = 180.0 if in_strict_reach else 60.0
                sc += (35.0 if dist_to_stop <= 4 else 10.0) - dist_to_stop * 5.0 - lat * 9.0
                if landing in self.world.verified_safe_cells:
                    sc += 10.0
                else:
                    sc -= unv_cost
                if u != mouse.pos:
                    p_u = scan.reconstruct(u)
                    if not p_u:
                        continue
                    if landing in p_u:
                        sc -= 12.0
                    cand_path = p_u + [landing]
                else:
                    cand_path = [landing]

                sc -= scan.cost.get(u, float(d)) * 0.45
                if sc > best_score:
                    best_score = sc
                    best_path = cand_path

        if best_path is not None:
            self.prev_targets[mouse.id] = best_path[-1]
            return best_path[: mouse.speed], None

        # Check if ALREADY at good surround position <= reach_cap seeing pred_pos -> turn in place or hold!
        cur_fwd = (pred_pos[0] - mouse.pos[0]) * nfx + (pred_pos[1] - mouse.pos[1]) * nfy
        if (
            not far_from_vuln
            and not _is_kite_unsafe(mouse.pos)
            and cur_fwd >= 1
            and manhattan(mouse.pos, stop_cell) <= reach_cap
            and mouse.pos not in ball_danger
            and self._has_clear_los(mouse.pos, pred_pos)
        ):
            return None, n_fac

        # Move closer toward staging zone of assigned surround slot
        stage_pts = [
            (stop_cell[0] - k * nfx, stop_cell[1] - k * nfy)
            for k in (1, 2, 3, 0)
        ]
        for sp in stage_pts:
            if (
                sp != aim_now
                and sp != pred_pos
                and sp not in blocked
                and sp not in reserved_end_cells
                and sp in scan.dist
                and not self.world.is_forbidden_labyrinth(sp)
                and not _is_kite_unsafe(sp)
            ):
                p = scan.reconstruct(sp)
                if p:
                    sliced = p[: mouse.speed]
                    if not _is_kite_unsafe(sliced[-1]) and (not far_from_vuln or len(sliced) == mouse.speed):
                        self.prev_targets[mouse.id] = sp
                        return sliced, None

        if not self.world.is_forbidden_labyrinth(stop_cell):
            cand = self._astar_ring_path(
                mouse=mouse,
                goals=[stop_cell],
                blocked=blocked,
                reserved_steps=reserved_steps,
                reserved_end_cells=reserved_end_cells,
                unv_cost=unv_cost,
                max_expansions=500,
            )
            if cand:
                sliced = cand[: mouse.speed]
                if not _is_kite_unsafe(sliced[-1]):
                    self.prev_targets[mouse.id] = sliced[-1]
                    return sliced, None

        return None, None

    def _plan_ring_pack_patrol(
        self,
        mouse: Mouse,
        scan: LocalScanResult,
        scan_walkable: set[Coord],
        blocked: set[Coord],
        pack_center: Coord,
        pack_spread: float,
        arc_offset: float,
        compass_lane: str,
        n_active_mice: int,
        reserved_end_cells: set[Coord],
        reserved_steps: set[tuple[int, Coord]],
        unv_cost: float,
        center: Optional[Coord],
        ring_r: Optional[float],
        forced_march_active: bool = False,
        far_from_vuln: bool = True,
        kite_danger_ranges: Optional[list[tuple[Coord, int]]] = None,
    ) -> list[Coord]:
        """Keep wolves tightly grouped along outer ring R_ring in Compass Formation."""
        k_ranges = kite_danger_ranges or []

        def _kite_pen(c: Coord) -> float:
            if any(manhattan(c, ep) <= er for ep, er in k_ranges):
                return 600.0
            return 0.0

        if center is None or ring_r is None:
            cands = [
                c
                for c in scan.visited_order
                if c != mouse.pos and c not in reserved_end_cells
            ]
            if not cands:
                return []
            best = max(
                cands,
                key=lambda c: -manhattan(c, pack_center) * 0.8 + min(scan.dist[c], mouse.speed) - _kite_pen(c),
            )
            p = scan.reconstruct(best)
            return p[: mouse.speed] if p else []

        cx, cy = center
        theta_m = math.atan2(mouse.pos[1] - cy, mouse.pos[0] - cx)
        theta_pack = math.atan2(pack_center[1] - cy, pack_center[0] - cx)

        spread_thresh = 6.5 + 0.45 * min(10, n_active_mice)
        laggard_arc = -(2.5 + 0.25 * min(10, n_active_mice))
        laggard_manh = 10
        vanguard_arc = 3.0 + 0.25 * min(10, n_active_mice)

        dist_to_pack = manhattan(mouse.pos, pack_center)
        is_strayed = n_active_mice >= 2 and dist_to_pack > laggard_manh
        is_laggard = arc_offset < laggard_arc or is_strayed
        is_too_far_ahead = (
            (not forced_march_active)
            and (not far_from_vuln)
            and (not is_laggard)
            and arc_offset > vanguard_arc
            and pack_spread > spread_thresh
        )

        if is_laggard:
            target_theta = theta_pack + self.pack_dir * (4.0 / max(30.0, ring_r))
            step_budget = mouse.speed
        elif is_too_far_ahead:
            target_theta = theta_m + self.pack_dir * (4.0 / max(30.0, ring_r))
            step_budget = max(1, min(2, mouse.speed - 3))
        else:
            target_theta = theta_m + self.pack_dir * (14.0 / max(30.0, ring_r))
            step_budget = mouse.speed

        lookahead = (
            int(round(cx + ring_r * math.cos(target_theta))),
            int(round(cy + ring_r * math.sin(target_theta))),
        )
        self.prev_targets[mouse.id] = lookahead

        # Compass Formation: choose lane radial offset & final-step facing
        tangent_dir, inward_dir, outward_dir = self._local_compass_axes(mouse.pos, center)
        if compass_lane == "OUTER":
            target_r = ring_r + 1.5
            desired_facing = inward_dir
        elif compass_lane == "INNER":
            target_r = ring_r - 1.5
            desired_facing = outward_dir
        else:
            target_r = ring_r
            desired_facing = tangent_dir

        fragile_unverified = (
            mouse.hp <= 50 and mouse.equipment.cap == 0 and bool(self.world.verified_safe_cells)
        )
        full_stride_mode = (forced_march_active or far_from_vuln) and not is_too_far_ahead and not is_laggard
        if step_budget >= 2 and (not is_laggard or compass_lane == "CENTER"):
            y_sign = self.world.y_up_sign
            lane_dir = tangent_dir if is_laggard else desired_facing
            lane_target_r = ring_r if is_laggard else target_r
            dfx, dfy = dir_vec(lane_dir, y_sign)
            tvx, tvy = dir_vec(tangent_dir, y_sign)
            static_walls = self.world.walls | self.world.border_cells | self.world.blocked_spawn_cells
            ball_danger = self.world.ball_danger_cells
            ball_edges = self.world.ball_danger_edges
            verified = self.world.verified_safe_cells

            best_comp_sc = -1e9
            best_comp_path: Optional[list[Coord]] = None
            min_prog = 1.5 if (step_budget >= 3 and compass_lane != "CENTER") else 1.0

            for u, d in scan.dist.items():
                if d > step_budget - 1:
                    continue
                landing = (u[0] + dfx, u[1] + dfy)
                if (
                    landing == mouse.pos
                    or landing in blocked
                    or landing in reserved_end_cells
                    or landing not in scan_walkable
                    or landing in ball_danger
                    or (u, landing) in ball_edges
                    or (d + 1, landing) in reserved_steps
                    or self.world.is_forbidden_labyrinth(landing)
                ):
                    continue
                if fragile_unverified and (
                    landing not in verified or (u != mouse.pos and u not in verified)
                ):
                    continue
                if compass_lane in ("OUTER", "INNER") and not is_laggard:
                    # Wall occlusion check: if turning inward/outward runs into wall or loses forward corridor vision, stay tangent
                    if (
                        (landing[0] + dfx, landing[1] + dfy) in static_walls
                        or (landing[0] + tvx, landing[1] + tvy) in static_walls
                        or (landing[0] + 2 * tvx, landing[1] + 2 * tvy) in static_walls
                    ):
                        continue

                tc = math.atan2(landing[1] - cy, landing[0] - cx)
                prog_arc = _wrap_angle(tc - theta_m) * self.pack_dir * ring_r
                if prog_arc < min_prog:
                    continue
                arc_c = _wrap_angle(tc - theta_pack) * self.pack_dir * ring_r
                radial_err = abs(math.hypot(landing[0] - cx, landing[1] - cy) - lane_target_r)
                if radial_err > 12.0:
                    continue

                if u != mouse.pos:
                    p_u = scan.reconstruct(u)
                    if not p_u:
                        continue
                    revisit_pen = -10.0 if landing in p_u else 8.0
                    cand_path = p_u + [landing]
                else:
                    revisit_pen = 0.0
                    cand_path = [landing]

                open_bonus = 5.0 if landing in self.world.active_frontiers else 0.0
                stride_bonus = (
                    (45.0 if len(cand_path) == step_budget else -14.0 * (step_budget - len(cand_path)))
                    if full_stride_mode
                    else 0.0
                )
                pack_pull = -manhattan(landing, pack_center) * 3.0 if is_strayed else 0.0
                sc = (
                    prog_arc * 3.0
                    - (0.0 if forced_march_active else max(0.0, arc_c - (vanguard_arc + 2.5)) * 3.0)
                    - radial_err * 3.5
                    + revisit_pen
                    + open_bonus
                    + stride_bonus
                    + pack_pull
                    - _kite_pen(landing)
                    - scan.cost.get(u, float(d)) * 0.45
                )
                if sc > best_comp_sc:
                    best_comp_sc = sc
                    best_comp_path = cand_path

            if best_comp_path is not None:
                return best_comp_path[:step_budget]

        cur_d2 = (mouse.pos[0] - cx) ** 2 + (mouse.pos[1] - cy) ** 2
        best_c: Optional[Coord] = None
        best_sc = -1e9
        for c, d in scan.dist.items():
            if d == 0 or c in reserved_end_cells:
                continue
            if self.world.is_forbidden_labyrinth(c):
                if (c[0] - cx) ** 2 + (c[1] - cy) ** 2 <= cur_d2:
                    continue
            rc = math.hypot(c[0] - cx, c[1] - cy)
            radial_err = abs(rc - (ring_r if is_laggard else target_r))
            if radial_err > 14.0 and not self.world.is_forbidden_labyrinth(mouse.pos):
                continue

            tc = math.atan2(c[1] - cy, c[0] - cx)
            arc_c = _wrap_angle(tc - theta_pack) * self.pack_dir * ring_r
            prog_arc = _wrap_angle(tc - theta_m) * self.pack_dir * ring_r

            if is_strayed:
                cohesion_sc = -manhattan(c, pack_center) * 4.5 + prog_arc * 1.5
            elif is_laggard:
                cohesion_sc = (
                    -abs(arc_c - 1.0) * 3.0 + prog_arc * 2.5 - manhattan(c, lookahead) * 1.2
                )
            elif is_too_far_ahead:
                cohesion_sc = -abs(arc_c - 3.5) * 4.0 + min(prog_arc, 2.0) * 1.5
            else:
                cohesion_sc = (
                    prog_arc * 3.2
                    - (0.0 if forced_march_active else max(0.0, arc_c - (vanguard_arc + 2.5)) * 3.5)
                    - manhattan(c, lookahead) * 0.8
                )

            if full_stride_mode:
                step_match = 40.0 if d == step_budget else -14.0 * abs(d - step_budget)
            else:
                step_match = 5.0 if d <= step_budget else -2.0 * (d - step_budget)
            open_bonus = 6.0 if c in self.world.active_frontiers else 0.0
            sc = (
                cohesion_sc
                + (
                    prog_arc * 3.0
                    if (forced_march_active and prog_arc > 0.0)
                    else (-25.0 if (forced_march_active and not is_laggard) else 0.0)
                )
                - radial_err * 3.5
                + step_match
                + open_bonus
                - _kite_pen(c)
                - scan.cost.get(c, float(d)) * 0.45
            )
            if sc > best_sc:
                best_sc = sc
                best_c = c

        if best_c is not None:
            p = scan.reconstruct(best_c)
            if p:
                path = p[:step_budget]
                if (
                    len(path) < step_budget
                    and best_c in self.world.active_frontiers
                    and not self.world.is_forbidden_labyrinth(best_c)
                ):
                    path = self._maybe_extend_ring_fog_step(
                        mouse, path, best_c, blocked, reserved_end_cells, prefer_toward=lookahead
                    )
                return path

        fallback = self._astar_ring_path(
            mouse=mouse,
            goals=[lookahead],
            blocked=blocked,
            reserved_steps=reserved_steps,
            reserved_end_cells=reserved_end_cells,
            unv_cost=unv_cost,
            max_expansions=500,
            allow_unknown=True,
        )
        if fallback:
            return fallback[:step_budget]
        return []

    def _astar_ring_path(
        self,
        mouse: Mouse,
        goals: list[Coord],
        blocked: set[Coord],
        reserved_steps: set[tuple[int, Coord]],
        reserved_end_cells: set[Coord],
        unv_cost: float,
        max_expansions: int = 500,
        allow_unknown: bool = False,
    ) -> Optional[list[Coord]]:
        if not goals:
            return None
        target = min(goals, key=lambda g: manhattan(mouse.pos, g))
        allowed_walkable = self.world.get_ring_walkable_cells()
        if mouse.pos not in allowed_walkable and mouse.pos in self.world.walkable_cells:
            allowed_walkable = allowed_walkable | {mouse.pos}

        return astar_toward_point(
            start=mouse.pos,
            target=target,
            walkable=allowed_walkable,
            blocked=blocked,
            allow_unknown=allow_unknown,
            max_expansions=max_expansions,
            visited_counts=self.world.visited_counts,
            verified_safe=self.world.verified_safe_cells,
            unverified_cost=unv_cost,
            teleport_links=self.world.teleport_links,
            dead_ends=self.world.dead_ends,
            reserved_steps=reserved_steps,
            reserved_ends=reserved_end_cells,
        )

    def _maybe_extend_ring_fog_step(
        self,
        mouse: Mouse,
        path: list[Coord],
        frontier: Coord,
        blocked: set[Coord],
        reserved_end_cells: set[Coord],
        prefer_toward: Coord,
    ) -> list[Coord]:
        if len(path) >= mouse.speed:
            return path
        if path and path[-1] != frontier:
            return path
        known = self.world.known_cells
        cur_p = frontier
        best_unk: Optional[Coord] = None
        best_d = 10**9
        for dx, dy in ORTHO_DIRS:
            nx, ny = cur_p[0] + dx, cur_p[1] + dy
            nxt = (nx, ny)
            if (
                nxt in known
                or nxt in blocked
                or nxt in reserved_end_cells
                or (cur_p, nxt) in self.world.ball_danger_edges
                or nxt in self.world.ball_danger_cells
                or self.world.is_forbidden_labyrinth(nxt)
            ):
                continue
            if self.world.frontier_is_wall_shadow(cur_p, nxt):
                continue
            d = abs(nx - prefer_toward[0]) + abs(ny - prefer_toward[1])
            if d < best_d:
                best_d = d
                best_unk = nxt
        if best_unk is None:
            return path
        return list(path) + [best_unk]

    def _enforce_fog_and_ring_safety(
        self,
        mouse: Mouse,
        path: list[Coord],
        blocked: set[Coord],
        reserved_end_cells: set[Coord],
        allow_deep_fog: bool = False,
    ) -> list[Coord]:
        if not path:
            return []
        safe: list[Coord] = []
        walkable = self.world.walkable_cells
        prev = mouse.pos
        center = self.world.estimated_center
        for idx, step in enumerate(path[: mouse.speed]):
            if step in blocked or step in self.world.ball_danger_cells:
                break
            if (prev, step) in self.world.ball_danger_edges:
                break
            if self.world.is_forbidden_labyrinth(step):
                if self.world.is_forbidden_labyrinth(prev) and center is not None:
                    cx, cy = center
                    if ((step[0] - cx) ** 2 + (step[1] - cy) ** 2) <= (
                        (prev[0] - cx) ** 2 + (prev[1] - cy) ** 2
                    ):
                        break
                else:
                    break
            if step in walkable:
                safe.append(step)
                prev = step
            else:
                if allow_deep_fog and step not in self.world.known_cells:
                    safe.append(step)
                    prev = step
                    continue
                if idx == 0 and step not in self.world.known_cells and step not in reserved_end_cells:
                    safe.append(step)
                elif (
                    step not in self.world.known_cells
                    and safe
                    and step not in reserved_end_cells
                ):
                    safe.append(step)
                break
        while safe and safe[-1] in reserved_end_cells:
            safe.pop()
        return safe

    def _best_safe_step(
        self,
        mouse: Mouse,
        blocked: set[Coord],
        reserved_end_cells: set[Coord],
        reserved_steps: set[tuple[int, Coord]],
        prefer_toward: Optional[Coord],
        enemies: list[EnemyMouse],
        allow_unknown: bool = False,
    ) -> list[Coord]:
        walkable = self.world.walkable_cells
        known = self.world.known_cells
        verified = self.world.verified_safe_cells
        unv_cost = _unverified_step_cost(mouse)
        hist = self.world.recent_positions.get(mouse.id)
        prev_pos = hist[-2] if hist and len(hist) >= 2 else self.world.prev_mouse_pos.get(mouse.id)
        mouse_forbidden = self.world.is_forbidden_labyrinth(mouse.pos)
        center = self.world.estimated_center

        best_cell: Optional[Coord] = None
        best_score = float("inf")
        spawn_origin = (
            self.world.mouse_spawn_pos.get(mouse.id)
            if mouse.id not in self.world.left_spawn_mice
            else None
        )
        cur_spawn_d = manhattan(spawn_origin, mouse.pos) if spawn_origin is not None else 0
        own_spawn_cells = self.world.spawn_cells | self.world.current_wave_spawn_cells
        cur_in_own_spawn = mouse.pos in own_spawn_cells

        for dx, dy in ORTHO_DIRS:
            nxt = (mouse.pos[0] + dx, mouse.pos[1] + dy)
            if nxt in blocked or nxt in reserved_end_cells:
                continue
            if spawn_origin is not None:
                if manhattan(spawn_origin, nxt) < cur_spawn_d:
                    continue
                if not cur_in_own_spawn and nxt in own_spawn_cells:
                    continue
            if (mouse.pos, nxt) in self.world.ball_danger_edges or nxt in self.world.ball_danger_cells:
                continue
            if self.world.is_forbidden_labyrinth(nxt):
                if not mouse_forbidden or center is None:
                    continue
                cx, cy = center
                if ((nxt[0] - cx) ** 2 + (nxt[1] - cy) ** 2) <= (
                    (mouse.pos[0] - cx) ** 2 + (mouse.pos[1] - cy) ** 2
                ):
                    continue

            is_walk = nxt in walkable
            if not is_walk and (not allow_unknown or nxt in known):
                continue

            score = float(self.world.visited_counts.get(nxt, 0)) * 1.5
            if not is_walk:
                score += unv_cost + 4.0
            elif nxt not in verified:
                score += unv_cost
            if nxt in self.world.dead_ends and mouse.pos not in self.world.dead_ends:
                score += 25.0
            if (1, nxt) in reserved_steps:
                score += 35.0
            if prev_pos is not None and nxt == prev_pos:
                score += 20.0
            if prefer_toward is not None:
                score += manhattan(nxt, prefer_toward) * 1.5

            for e in enemies:
                ed = manhattan(nxt, e.pos)
                if ed == 0:
                    score += 75.0
                elif ed == 1 and e.dashCooldown == 0 and mouse.hp <= 50 and e.hp > 30:
                    score += 55.0

            if score < best_score:
                best_score = score
                best_cell = nxt

        return [best_cell] if best_cell else []

    def _break_collision_deadlock(
        self,
        mouse: Mouse,
        blocked: set[Coord],
        reserved_end_cells: set[Coord],
        reserved_steps: set[tuple[int, Coord]],
        enemies: list[EnemyMouse],
        pack_center: Coord,
    ) -> list[Coord]:
        for allow_unk in (False, True):
            step = self._best_safe_step(
                mouse,
                blocked,
                reserved_end_cells,
                reserved_steps=reserved_steps,
                prefer_toward=pack_center,
                enemies=enemies,
                allow_unknown=allow_unk,
            )
            if step:
                return step
        return []

    def _pick_combat_or_peek_facing(
        self,
        mouse: Mouse,
        ring_enemies: list[EnemyMouse],
        blocked: set[Coord],
    ) -> Optional[str]:
        best_e = min(
            (e for e in ring_enemies if manhattan(mouse.pos, e.pos) <= 5),
            key=lambda e: manhattan(mouse.pos, e.pos),
            default=None,
        )
        if best_e is not None:
            t_dir = _best_toward_dir(mouse.pos, best_e.pos, self.world.y_up_sign)
            if t_dir is not None:
                return t_dir
        known = self.world.known_cells | blocked
        for dx, dy in ORTHO_DIRS:
            nxt = (mouse.pos[0] + dx, mouse.pos[1] + dy)
            if nxt not in known:
                return vec_to_facing(dx, dy, self.world.y_up_sign)
        return None

    def _anytime_fallback(
        self,
        mouse: Mouse,
        blocked: set[Coord],
        reserved_end_cells: set[Coord],
        reserved_steps: set[tuple[int, Coord]],
        enemies: list[EnemyMouse],
    ) -> tuple[CommandMouse, list[Coord]]:
        step = self._best_safe_step(
            mouse,
            blocked,
            reserved_end_cells,
            reserved_steps=reserved_steps,
            prefer_toward=None,
            enemies=enemies,
            allow_unknown=True,
        )
        if step:
            return CommandMouse(id=mouse.id, path=[[step[0][0], step[0][1]]]), step
        return CommandMouse(id=mouse.id), []

    def _reserve_mouse_path(
        self,
        mouse_id: str,
        path: list[Coord],
        planned_paths: dict[str, list[Coord]],
        reserved_end_cells: set[Coord],
        reserved_steps: set[tuple[int, Coord]],
    ) -> None:
        if not path:
            return
        planned_paths[mouse_id] = list(path)
        end_cell = path[-1]
        reserved_end_cells.add(end_cell)
        for step_idx in range(1, 8):
            cell = path[step_idx - 1] if step_idx - 1 < len(path) else end_cell
            reserved_steps.add((step_idx, cell))


def _best_toward_dir(src: Coord, dst: Coord, y_up_sign: int) -> Optional[str]:
    dx = dst[0] - src[0]
    dy = dst[1] - src[1]
    if abs(dx) >= abs(dy) and dx != 0:
        return "right" if dx > 0 else "left"
    if dy != 0:
        return vec_to_facing(0, 1 if dy > 0 else -1, y_up_sign)
    return None
