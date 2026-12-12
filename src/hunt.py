"""Kill-first planning. Keep both packs independent of the evacuation route."""

from __future__ import annotations

import itertools
import math
import time
from collections import deque

from .delivery import TurnMap, neighbors
from .models import CommandMouse, CommandPlayer, Coord, EnemyMouse, Mouse, PlayerResponse
from .pathfinding import find_dash_path
from .strategy import DashCandidate, _strike_damage_facings, plan_legal_dash
from .world import WorldMemory, dir_vec, manhattan, opposite_facing, vec_to_facing

FACINGS = ("up", "right", "down", "left")


def effective(damage: list[int], armor: int) -> int:
    return sum(damage) - (max(damage, default=0) if armor else 0)


def value(e: EnemyMouse) -> int:
    gear = e.equipment
    return (12 * min(5, e.pocket.coins) + 10 * bool(gear.boots or gear.cap or gear.armor or gear.belt)
            + 8 * (not e.dashCooldown) + 5 * (e.hp <= 50))


class HuntMap(TurnMap):
    def __init__(self, world: WorldMemory, state: PlayerResponse, deadline: float):
        super().__init__(world, state)
        self.deadline = deadline
        # The arena reports a trigger one tick after the actual contact.
        self.active = {p for p in world.known_trap_turns if world.is_trap_active(p, state.turnNo)}
        self.expiring = {p for p, seen in world.known_trap_turns.items() if state.turnNo == seen + 4}
        self.safe = world.verified_safe_cells | (world.known_trap_turns.keys() - self.active)
        self.blocked = self.active | world.blocked_spawn_cells | self.exits | {self.center}
        self.floor = world.walkable_cells - self.blocked
        self.blocked.update(self.balls)
        self.hot = {p for p, expiry in world.ball_hotspots.items() if expiry > state.turnNo}
        # A fresh hit without a visible ball: infer the corridor from
        # aligned impacts or the longer uninterrupted axis.
        hits = {p for p in self.hot if world.ball_hotspots[p] >= state.turnNo + 9}
        for x, y in hits - self.balls:
            def evidence(axis):
                dx, dy = axis
                cells = [(x + dx*i, y + dy*i) for i in (-3, -2, -1, 1, 2, 3)]
                return sum((p in self.floor) + 10 * (p in hits) for p in cells)

            dx, dy = max(((0, 1), (1, 0)), key=evidence)
            for sign in (-1, 1):
                for i in range(1, 7):
                    q = x + dx*i*sign, y + dy*i*sign
                    if q in world.walls:
                        break
                    self.balls.add(q)
        self.blocked.update(self.balls)
        self.sight = {}
        self.distances: dict[Coord, dict[Coord, int]] = {}
        self.threats = {m.id: self.incoming(m) for m in state.mice}

    def visible(self, e: EnemyMouse, p: Coord) -> bool:
        """Approximate opponent vision (180-deg + parallel wall edge +1 peek)."""
        key = e.id, p
        if key in self.sight:
            return self.sight[key]
        x, y = e.pos
        fx, fy = dir_vec(e.facing, self.world.y_up_sign)
        walls = self.world.walls

        def _los_from(ox: int, oy: int) -> bool:
            dx, dy = p[0] - ox, p[1] - oy
            if dx * fx + dy * fy < 0:
                return False
            length = max(abs(dx), abs(dy))
            return not any(
                (ox + round(dx * i / length), oy + round(dy * i / length)) in walls
                for i in range(1, length)
            )

        seen = _los_from(x, y)
        if not seen:
            # Rule: if mouse is adjacent to a wall and facing parallel to it, add +1 forward cell's FOV
            px, py = -fy, fx
            if (x + px, y + py) in walls or (x - px, y - py) in walls:
                nx, ny = x + fx, y + fy
                if (nx, ny) not in walls:
                    seen = _los_from(nx, ny)
        self.sight[key] = seen
        return seen

    def incoming(self, m: Mouse) -> dict[str, int]:
        slots = set()
        if not m.immunityTurns:
            for e in self.state.enemy:
                if e.dashCooldown or e.facing in slots or manhattan(m.pos, e.pos) > e.max_dash + 1:
                    continue
                if self.visible(e, m.pos) and find_dash_path(
                    e.pos, e.facing, m.pos, e.max_dash, self.floor, self.blocked, self.world.y_up_sign
                ):
                    slots.add(e.facing)
        return {f: effective([_strike_damage_facings(d, f) for d in slots], m.equipment.armor)
                for f in FACINGS}

    def reflex(self, m: Mouse) -> CommandMouse | None:
        if m.pos in self.balls or m.pos in self.next_balls or m.pos in self.hot:
            return None
        risk = self.threats[m.id]
        current = risk[m.facing]
        best = min(risk, key=risk.get)
        if current >= m.hp:
            if risk[best] < m.hp:
                return CommandMouse(id=m.id, facing=best)
            for k in range(1, min(2, m.pocket.cheese) + 1):
                if min(100, m.hp + 50 * k) > current:
                    return CommandMouse(id=m.id, heal=k)
        if current >= 50 and risk[best] < current:
            return CommandMouse(id=m.id, facing=best)
        if m.hp <= 50 and m.pocket.cheese and current < 50:
            return CommandMouse(id=m.id, heal=1)
        return None

    def combos(self, rejoin: set[str]) -> dict[str, DashCandidate]:
        """Enumerate legal volleys, then maximize kills across targets and shared stops."""
        bits = {m.id: 1 << i for i, m in enumerate(self.state.mice)}
        options = []
        for e in sorted(self.state.enemy, key=lambda e: (e.hp, -value(e))):
            if e.immunityTurns or not e.seenBy or time.monotonic() > self.deadline - .014:
                continue
            hits = []
            for m in self.state.mice:
                if time.monotonic() >= self.deadline - .013:
                    break
                cur_threat = self.threats[m.id][m.facing]
                best_turn_threat = min(self.threats[m.id].values())
                max_heal_hp = min(100, m.hp + 50 * min(2, m.pocket.cheese))
                doomed_if_stays = cur_threat >= m.hp and best_turn_threat >= m.hp and max_heal_hp <= cur_threat
                if (m.id in rejoin or m.dashCooldown or m.immunityTurns or m.id not in e.seenBy
                        or (cur_threat >= m.hp and not doomed_if_stays) or m.pos in self.balls
                        or m.pos in self.hot or manhattan(m.pos, e.pos) > m.boosted_dash_range + 1):
                    continue
                blocked = self.blocked | self.hot
                if m.id in self.world.left_spawn_mice:
                    blocked.update(self.world.current_wave_spawn_cells)
                if m.hp <= 50 and not m.equipment.cap:
                    blocked.update(self.world.bags)
                attempt = plan_legal_dash(m, e, self.floor, blocked, True, self.world.y_up_sign)
                if not attempt:
                    continue
                path, boost, damage, stop = attempt
                if doomed_if_stays and stop == m.pos:
                    continue
                if stop in self.next_balls or stop in self.expiring or (stop != m.pos and stop in self.reserved):
                    continue
                counters = {other.facing for other in self.state.enemy if other.id != e.id
                            and other.dashCooldown <= 1 and manhattan(other.pos, stop) <= other.max_threat_range + 1}
                remaining = m.hp - cur_threat
                if not doomed_if_stays and counters and remaining <= 50 * max(0, len(counters) - int(bool(m.equipment.armor))):
                    ally_near = any(a.id != m.id and manhattan(a.pos, stop) <= 8 for a in self.state.mice)
                    if not (len(counters) == 1 and remaining > 50) and not (e.pocket.coins >= 3 and ally_near and len(counters) <= 2):
                        continue
                hits.append(DashCandidate(m, e, path, stop, damage, boost, 0, m.facing))

            choices = []
            for size in range(1, min(len(hits), 4) + 1):
                for team in itertools.combinations(hits, size):
                    stops = frozenset(h.stop_cell for h in team)
                    if len(stops) != size:
                        continue
                    damage = effective([h.damage for h in team], e.equipment.armor)
                    lethal = damage >= e.hp
                    mask = sum(bits[h.mouse.id] for h in team)
                    if not lethal:
                        # Keep a finisher out of other volleys, even if it
                        # would have to reuse one attack direction next turn.
                        if (not damage or e.dashCooldown < 2 or e.pocket.coins < 2 or size > 2
                                or any(h.use_boost for h in team)):
                            continue
                        reserve = next((h for h in hits if not bits[h.mouse.id] & mask
                                        and h.damage + damage >= e.hp and not h.use_boost), None)
                        if reserve is None:
                            continue
                        mask |= bits[reserve.mouse.id]
                    # Prefer a volley that still kills after a possible turn.
                    robust = all(effective([_strike_damage_facings(h.mouse.facing, f) for h in team],
                                           e.equipment.armor) >= e.hp for f in FACINGS)
                    cost = sum(len(h.path) + 25 * h.use_boost + (100 - h.mouse.hp) // 10
                               - 2 * bool(h.mouse.equipment.armor) for h in team)
                    quality = value(e) + 6 * robust - 8 * size - cost if lethal else 1
                    choices.append((mask, stops, (int(lethal), quality), team))
            if choices:
                options.append(choices)

        # Seven mice bound the mask space. Include stop cells so neighbouring
        # targets cannot silently steal the same landing from each other.
        plans = {(0, frozenset()): ((0, 0), ())}
        for choices in options:
            if time.monotonic() >= self.deadline - .010:
                break
            for (mask, used), (score, volley) in list(plans.items()):
                if time.monotonic() >= self.deadline - .009:
                    break
                for extra, stops, gain, team in choices:
                    if mask & extra or not stops.isdisjoint(used):
                        continue
                    key = mask | extra, used | stops
                    rank = score[0] + gain[0], score[1] + gain[1]
                    if key not in plans or rank > plans[key][0]:
                        plans[key] = rank, volley + team
            if len(plans) > 256:
                plans = dict(sorted(plans.items(), key=lambda item: item[1][0], reverse=True)[:256])
        chosen = max(plans.values(), key=lambda item: item[0])[1]
        return {h.mouse.id: h for h in sorted(chosen, key=lambda h: h.damage)}

    def patrol(self, start: Coord, side: int) -> Coord:
        """Scout fresh corridors on opposite tangents while searching for contact."""
        cx, cy = self.center
        rx, ry = start[0] - cx, start[1] - cy
        radius = max(1, math.hypot(rx, ry))
        queue = deque([(start, 0)])
        seen = {start}
        best, goal = -math.inf, start
        while queue and len(seen) < 700 and time.monotonic() < self.deadline - .004:
            p, steps = queue.popleft()
            for q in neighbors(p):
                if q in seen or q in self.blocked:
                    continue
                seen.add(q)
                fog = q not in self.floor
                if fog and not self.unknown(q):
                    continue
                if not fog:
                    queue.append((q, steps + 1))
                dx, dy = q[0] - start[0], q[1] - start[1]
                tangent = side * (rx * dy - ry * dx) / radius
                score = (2 * tangent + 18 * fog - .6 * steps
                         - 8 * self.world.visited_counts.get(q, 0)
                         - 1.5 * abs(math.dist(q, self.center) - radius))
                if score > best:
                    best, goal = score, q
        return goal

    def distance_field(self, goal: Coord) -> dict[Coord, int]:
        """Share distances around walls, even when the target is behind a bend."""
        if goal not in self.distances:
            dist = {goal: 0}
            queue = deque([goal])
            while queue and len(dist) < 850 and time.monotonic() < self.deadline - .004:
                p = queue.popleft()
                for q in neighbors(p):
                    if q in self.floor and q not in dist and q not in self.balls:
                        dist[q] = dist[p] + 1
                        queue.append(q)
            self.distances[goal] = dist
        return self.distances[goal]

    def route(self, m: Mouse, goal: Coord, point: bool, facing: str | None,
              evade: bool, sweep: set[Coord], evac: bool = False) -> list[Coord]:
        forbidden = self.world.current_wave_spawn_cells if m.id in self.world.left_spawn_mice else ()
        start = m.pos
        dist = self.distance_field(goal)
        danger = start in self.balls or start in self.hot or start in self.next_balls
        fresh = m.id not in self.world.left_spawn_mice
        allow_goals = self.exits | self.world.evac_cells | {self.center} if evac else set()
        # A local breadth-first search keeps the step limit independent of risk.
        queue = deque([(start, [], 0)])
        costs = {start: 0}
        best, path = math.inf, []
        dead_ends = self.world.dead_ends
        goal_in_dead_end = goal in dead_ends
        while queue and time.monotonic() < self.deadline:
            p, route, risk = queue.popleft()
            for q in neighbors(p):
                if q in forbidden or (q in self.blocked and q not in allow_goals) or q in self.hot or q in self.probing:
                    continue
                fog = (q not in self.floor) and (q not in allow_goals)
                if fog and (not (point or fresh) or not self.unknown(q) or p in self.reserved):
                    continue
                if m.hp <= 50 and not m.equipment.cap and q in self.world.bags:
                    continue
                extra = 0.0
                if q in allow_goals:
                    extra = 0.0
                elif q not in self.safe and not danger:
                    if point or fresh:
                        extra = .3
                    elif m.hp <= 50 and not m.equipment.cap:
                        extra = 200.0
                    else:
                        extra = 30.0
                if q in dead_ends and not goal_in_dead_end and not evac:
                    extra += 45.0
                cost = risk + 1 + extra
                if cost >= costs.get(q, math.inf):
                    continue
                costs[q] = cost
                candidate = route + [q]
                if not fog and len(candidate) < m.speed and q not in allow_goals:
                    queue.append((q, candidate, cost))
                if q in self.reserved or q in self.next_balls or q in self.expiring:
                    continue
                final = vec_to_facing(q[0] - p[0], q[1] - p[1], self.world.y_up_sign)
                remaining = dist.get(q, 4 + manhattan(q, goal))
                score = 10 * remaining + cost + 10 * self.world.recent_positions[m.id].count(q)
                if evac and q in allow_goals:
                    score -= 200
                if facing and final == facing:
                    score -= 65
                for e in self.state.enemy:
                    d = manhattan(q, e.pos)
                    if e.dashCooldown <= 1 and d <= e.max_threat_range + 1 and self.visible(e, q):
                        score += (140 if evade or (m.hp <= 50 and not m.equipment.armor) else 15) + 35 * (final == e.facing)
                    elif e.dashCooldown <= 1 and d <= e.max_threat_range + 4 and final == e.facing and self.visible(e, q):
                        score += 20
                    if evade and d < 14:
                        score += 12 * (14 - d)
                if not evac and q in sweep and (m.hp > 50 or m.equipment.cap) and (m.id, q) not in self.world.ignored_bags_by_mouse:
                    score -= 280
                if not evac and q in self.world.cheese and m.pocket.cheese < m.max_cheese:
                    score -= 120
                if not evac and q in self.world.bags and (m.id, q) not in self.world.ignored_bags_by_mouse:
                    score -= 75
                if not evac and q in self.world.coins and m.pocket.coins < m.max_coins:
                    score -= 20
                if score < best:
                    best, path = score, candidate
        return path


class HuntStrategy:
    def __init__(self, total_turns: int = 900, explicit_center: Coord | None = None):
        self.total_turns = total_turns
        self.world = WorldMemory(explicit_center=explicit_center, delivery_mode=True)
        self.center = explicit_center
        self.groups: dict[str, int] = {}
        self.roles: dict[str, str] = {}
        self.rejoin: set[str] = set()
        self.pending: set[Coord] = set()
        self._crippled_turns: int = 0

    def packs(self, state: PlayerResponse) -> list[list[Mouse]]:
        if not self.groups:
            ordered = sorted(state.mice, key=lambda m: (-m.equipment.cap, -m.hp, m.pocket.coins, m.id))
            self.groups = {m.id: i % 2 for i, m in enumerate(ordered)}
        self.rejoin.update(mv.mouseId for mv in state.moves if mv.reason == "teleport")
        for m in state.mice:
            if m.id not in self.rejoin:
                continue
            near = min((a for a in state.mice if a.id not in self.rejoin),
                       key=lambda a: manhattan(a.pos, m.pos), default=None)
            if near is None:
                self.rejoin.discard(m.id)
            else:
                self.groups[m.id] = self.groups.get(near.id, 0)
                if manhattan(m.pos, near.pos) <= 6:
                    self.rejoin.discard(m.id)
        teams = [[m for m in state.mice if self.groups.get(m.id, 0) == g] for g in (0, 1)]
        if min(map(len, teams)) < 3:
            teams = [list(state.mice)]
        self.roles.clear()
        for team in teams:
            team.sort(key=lambda m: (m.id in self.rejoin, not m.equipment.cap, -m.hp, m.pocket.coins))
            for m in team:
                self.roles[m.id] = "REJOIN_PACK" if m.id in self.rejoin else "STRIKER"
            if team[0].id not in self.rejoin and (team[0].equipment.cap or team[0].hp >= 75):
                self.roles[team[0].id] = "POINT"
            flank = max((m for m in team[1:] if m.id not in self.rejoin and m.hp > 50),
                        key=lambda m: m.equipment.boots, default=None)
            if flank:
                self.roles[flank.id] = "FLANKER"
        return teams

    def decide(self, state: PlayerResponse, turns_remaining_hint: int | None = None) -> CommandPlayer:
        deadline = time.monotonic() + .034
        w = self.world
        if w.round_id != state.roundId:
            w.reset_for_round(state.roundId, self.center)
        w.update(state)
        cmd = CommandPlayer(roundId=state.roundId, turnNo=state.turnNo)
        if w.wave_respawned_this_turn or not state.mice:
            self.groups.clear()
            self.rejoin.clear()
            self.pending.clear()
            self._crippled_turns = 0
        if not state.mice:
            return cmd

        if 1 <= len(state.mice) <= 2 and all(m.hp <= 30 and m.pocket.cheese == 0 for m in state.mice):
            self._crippled_turns += 1
        else:
            self._crippled_turns = 0

        turns_left = (
            turns_remaining_hint
            if turns_remaining_hint is not None
            else max(0, self.total_turns - state.turnNo)
        )
        board = HuntMap(w, state, deadline)
        teams = self.packs(state)
        attacks = board.combos(self.rejoin)

        # Emergency recall ONLY when <= 2 crippled mice remain without kill options and > 40 turns left
        if (
            len(state.mice) <= 2
            and not attacks
            and self._crippled_turns >= 2
            and turns_left > 40
            and not any(manhattan(m.pos, e.pos) <= 12 for m in state.mice for e in state.enemy)
        ):
            return CommandPlayer(roundId=state.roundId, turnNo=state.turnNo, mice=[], recall=True)

        evac_goals = board.exits or w.evac_cells
        evac_mice: set[str] = set()
        if evac_goals:
            for m in state.mice:
                if m.id in attacks:
                    continue
                d_ev = min(manhattan(m.pos, eg) for eg in evac_goals)
                if m.pocket.coins >= (6 if m.equipment.belt > 0 else 4) or (
                    m.pocket.coins >= 1 and turns_left <= d_ev // max(1, m.speed) + 15
                ):
                    evac_mice.add(m.id)

        sweep = self.pending.intersection(w.bags)
        self.pending = {a.enemy.pos for a in attacks.values()}
        paths = {}
        actions = {}
        for mid, a in attacks.items():
            board.reserved.add(a.stop_cell)
            paths[mid] = a.path[:-1]
            actions[mid] = CommandMouse(id=mid, target=a.enemy.id, path=list(map(list, a.path)),
                                        boost=True if a.use_boost else None)
        for m in state.mice:
            if m.id not in actions and (reflex := board.reflex(m)):
                actions[m.id] = reflex

        for g, pack in enumerate(teams):
            point = pack[0]
            available = [m for m in pack if m.id not in self.rejoin and m.id not in evac_mice]
            target = min((e for e in state.enemy if e.immunityTurns <= 2),
                         key=lambda e: 5 * manhattan(point.pos, e.pos) - value(e), default=None)
            nearby = [e for e in state.enemy if manhattan(e.pos, point.pos) <= 16]
            evade = bool(nearby) and (len(available) <= 2 or len(nearby) > len(available))
            if target and not evade:
                goal = target.pos
            else:
                tracks = [p for eid, p in w.enemy_last_pos.items()
                          if 0 < state.turnNo - w.enemy_last_seen_turn.get(eid, -100) <= 4
                          and 3 < manhattan(p, point.pos) <= 32]
                goal = min(tracks, key=lambda p: manhattan(point.pos, p)) if tracks and not evade else (
                    board.patrol(point.pos, 1 if g == 0 else -1)
                )
            # Keep the scout within a turn of support, instead of carrying
            # on alone when a hatch or a heal delays the column.
            tail = [a for a in available if a.id != point.id]
            if tail and not evade and not target and min(manhattan(point.pos, a.pos) for a in tail) > 10:
                goal = min(tail, key=lambda a: manhattan(point.pos, a.pos)).pos
            slots: dict[str, str] = {}
            slot_goals: dict[str, Coord] = {}
            if target and not evade and manhattan(point.pos, target.pos) <= 16:
                axes = [target.facing, opposite_facing(target.facing)]
                axes.extend(f for f in FACINGS if f not in axes)
                ready = [m for m in available if m.id not in actions and m.dashCooldown <= 1]
                for f in axes:
                    dx, dy = dir_vec(f, w.y_up_sign)
                    stop = target.pos[0] - dx, target.pos[1] - dy
                    if stop not in board.floor or stop in board.blocked or not ready:
                        continue
                    pick = min(ready, key=lambda m: (m.facing != f, self.roles[m.id] != "FLANKER",
                                                      manhattan(m.pos, stop)))
                    slots[pick.id] = f
                    slot_goals[pick.id] = stop
                    ready.remove(pick)

            for m in pack:
                if m.id in actions:
                    continue
                board.reserved.discard(m.pos)
                is_evac = m.id in evac_mice and bool(evac_goals)
                facing = None if is_evac else slots.get(m.id)
                danger = m.pos in board.balls or m.pos in board.hot or m.pos in board.next_balls
                regroup = (not is_evac) and (m.id in self.rejoin or manhattan(m.pos, point.pos) > 16)
                if is_evac:
                    dest = min(evac_goals, key=lambda eg: manhattan(m.pos, eg))
                elif regroup:
                    dest = min((a.pos for a in state.mice if a.id not in self.rejoin),
                               key=lambda p: manhattan(m.pos, p), default=goal)
                else:
                    dest = slot_goals.get(m.id, goal)
                if (facing and facing != m.facing and not danger and not regroup and target
                        and manhattan(m.pos, target.pos) <= m.dash_range
                        and not board.threats[m.id][m.facing]):
                    actions[m.id] = CommandMouse(id=m.id, facing=facing)
                    board.reserved.add(m.pos)
                    continue
                path = board.route(m, dest, self.roles[m.id] == "POINT", facing, evade, sweep, evac=is_evac)
                if path:
                    board.reserved.add(path[-1])
                    if path[-1] not in board.floor:
                        board.reserved.add(path[-2] if len(path) > 1 else m.pos)
                    if self.roles[m.id] == "POINT":
                        board.probing.update(q for q in path if q not in board.safe and
                                             sum(n in board.floor for n in neighbors(q)) >= 3)
                    paths[m.id] = path
                    actions[m.id] = CommandMouse(id=m.id, path=list(map(list, path)))
                elif target or any(q in board.floor or board.unknown(q) for q in neighbors(m.pos)):
                    look = facing or (opposite_facing(target.facing) if target else None)
                    if not look or look == m.facing:
                        look = FACINGS[(FACINGS.index(m.facing) + 1) % 4]
                    actions[m.id] = CommandMouse(id=m.id, facing=look)
                    board.reserved.add(m.pos)
                else:
                    # No view or movement to gain in a completely sealed cell.
                    board.reserved.add(m.pos)
        w.record_sent_commands(paths, state.turnNo)
        cmd.mice = list(actions.values())
        return cmd
