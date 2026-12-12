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
    # Cargo is a pickup, not part of the kill reward.
    return (2 * min(5, e.pocket.coins) + 4 * bool(gear.boots or gear.cap or gear.belt)
            + 15 * bool(e.dashCooldown) + 15 * (e.hp <= 50) + 10 * (e.hp <= 20)
            - 15 * bool(gear.armor) - 12 * e.immunityTurns)


class HuntMap(TurnMap):
    def __init__(self, world: WorldMemory, state: PlayerResponse, deadline: float):
        super().__init__(world, state)
        self.deadline = deadline
        # The arena reports a trigger one tick after the actual contact.
        self.active = {p for p in world.known_trap_turns if world.is_trap_active(p, state.turnNo)}
        self.expiring = {p for p, seen in world.known_trap_turns.items() if state.turnNo == seen + 4}
        self.safe = world.verified_safe_cells | (world.known_trap_turns.keys() - self.active)
        self.blocked = self.active | world.blocked_spawn_cells | self.exits | {self.center}
        if all(m.id in world.left_spawn_mice for m in state.mice):
            self.blocked.update(world.current_wave_spawn_cells - self.starts)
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
        self.exposure: dict[Coord, tuple[set[str], int]] = {}
        self.next_ready = [(e, e.pos, e.max_threat_range + 1) for e in state.enemy if e.dashCooldown <= 1]
        self.support: list[Coord] = []
        self.lost: list[Coord] = []
        self.prey: EnemyMouse | None = None
        self.sheltered: set[str] = set()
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

    def danger_at(self, p: Coord) -> tuple[set[str], int]:
        """Next-turn exposed attack slots and distance to the nearest ready enemy.

        A protected attacker may spend its immunity on a dash. Enemies behind
        walls still exert proximity pressure, but not a direct shot.
        """
        if p not in self.exposure:
            slots = set()
            nearest = 20
            for e, pos, reach in self.next_ready:
                d = manhattan(p, pos)
                nearest = min(nearest, d)
                if d <= reach and self.visible(e, p):
                    slots.add(e.facing)
            self.exposure[p] = slots, nearest
        return self.exposure[p]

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

    def vulnerable_after_walk(self, m: Mouse) -> bool:
        # Keep a buffer for another side hit, even if currently healthy.
        return m.hp <= 50 or m.hp - self.threats[m.id][m.facing] <= 30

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
        if (m.hp <= 70 or current >= m.hp - 20) and current >= 50 and risk[best] < current:
            return CommandMouse(id=m.id, facing=best)
        if m.hp <= 50 and m.pocket.cheese and current < 50:
            return CommandMouse(id=m.id, heal=1)
        return None

    def rival_attacks(self, target: EnemyMouse) -> dict[str, set[str]]:
        """Potential damage in this strike phase, grouped by opposing team."""
        teams: dict[str, set[str]] = {}
        if not target.teamId:
            return teams
        for other in self.state.enemy:
            if (not other.teamId or other.teamId == target.teamId or other.dashCooldown
                    or other.id in self.sheltered or other.id == target.id
                    or manhattan(other.pos, target.pos) > other.max_dash + 1
                    or not self.visible(other, target.pos)):
                continue
            dx, dy = dir_vec(other.facing, self.world.y_up_sign)
            stop = target.pos[0] - dx, target.pos[1] - dy
            if stop != other.pos and stop in self.reserved:
                continue
            if find_dash_path(other.pos, other.facing, target.pos, other.max_dash,
                              self.floor, self.blocked, self.world.y_up_sign):
                teams.setdefault(other.teamId, set()).add(other.facing)
        return teams

    def combos(self, rejoin: set[str]) -> dict[str, DashCandidate]:
        """Enumerate legal volleys, then maximize kills across targets and shared stops."""
        bits = {m.id: 1 << i for i, m in enumerate(self.state.mice)}
        # A normal walker is stationary during dashes. A second dasher
        # can vacate its origin, but only if both are in the selected plan.
        origins = {m.pos: m.id for m in self.state.mice}
        movable = {m.pos for m in self.state.mice if m.id not in rejoin and not m.dashCooldown}
        options = []
        for e in sorted(self.state.enemy, key=lambda e: (e.hp, -value(e))):
            if (e.immunityTurns or not e.seenBy or e.id in self.sheltered
                    or e.pos in self.world.blocked_spawn_cells
                    or time.monotonic() > self.deadline - .014):
                continue
            hits = []
            escape = set()
            for m in self.state.mice:
                if time.monotonic() >= self.deadline - .013:
                    break
                cur_threat = self.threats[m.id][m.facing]
                best_turn_threat = min(self.threats[m.id].values())
                max_heal_hp = min(100, m.hp + 50 * min(2, m.pocket.cheese))
                doomed_if_stays = cur_threat >= m.hp and best_turn_threat >= m.hp and max_heal_hp <= cur_threat
                if (m.id in rejoin or m.dashCooldown or m.id not in e.seenBy
                        or m.pos in self.balls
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
                if (stop in self.next_balls or stop in self.expiring
                        or (stop in self.reserved and stop not in movable)):
                    continue
                if boost and m.hp <= 50 and m.pocket.cheese <= 1 and e.pocket.coins < 2:
                    continue
                counters = {other.facing for other, pos, reach in self.next_ready
                            if other.id != e.id and manhattan(pos, stop) <= reach and self.visible(other, stop)}
                # A dash can change position before an ordinary move. Only
                # trade a viable guard for a clean landing and a finishing shot.
                if cur_threat >= m.hp and not doomed_if_stays and (
                        counters or stop == m.pos or not e.dashCooldown):
                    continue
                # The same attackers cannot both hit the starting cell
                # now and immediately dash again to punish the landing.
                remaining = m.hp if stop != m.pos or doomed_if_stays else m.hp - cur_threat
                armor = m.equipment.armor and not cur_threat
                minimum = min(effective([_strike_damage_facings(d, f) for d in counters], armor)
                              for f in FACINGS)
                if not doomed_if_stays and minimum >= remaining:
                    continue
                if (doomed_if_stays and not counters and e.dashCooldown >= 2
                        and not boost and stop != m.pos and not e.equipment.armor):
                    escape.add(m.id)
                risk = len(counters) * 8 + cur_threat // 3 + 3 * m.immunityTurns
                hits.append(DashCandidate(m, e, path, stop, damage, boost, risk, m.facing))

            if not hits:
                continue
            rivals = self.rival_attacks(e)
            rival_damage = [max((sum(_strike_damage_facings(d, f) for d in axes)
                                 for axes in rivals.values()), default=0) for f in FACINGS]
            rival_best = rival_damage[FACINGS.index(e.facing)]
            choices = []
            for size in range(1, min(len(hits), 4) + 1):
                for team in itertools.combinations(hits, size):
                    stops = frozenset(h.stop_cell for h in team)
                    if len(stops) != size:
                        continue
                    damage = effective([h.damage for h in team], e.equipment.armor)
                    lethal = damage >= e.hp
                    mask = sum(bits[h.mouse.id] for h in team)
                    if not lethal and size == 1 and team[0].mouse.id in escape:
                        # No turn, heal or walk saves this mouse. Disengage
                        # via a target on cooldown if no kill uses this dash.
                        choices.append((mask, stops, (0, 3 + damage // 10), team))
                        continue
                    if (not lethal and rival_best and damage > rival_best
                            and damage + rival_best >= e.hp and not e.equipment.armor
                            and all(h.mouse.facing not in axes for h in team for axes in rivals.values())
                            and e.dashCooldown and all(h.mouse.hp >= 80 and not h.use_boost
                                                      and not h.mouse.immunityTurns
                                                      and h.pre_cell_score <= 8 for h in team)):
                        # A smaller rival hit could finish the target with
                        # us in the lead. Never displace a self-sufficient kill.
                        choices.append((mask, stops, (0, 2), team))
                        continue
                    if not lethal:
                        # Keep a finisher out of other volleys, even if it
                        # would have to reuse one attack direction next turn.
                        if (not damage or e.dashCooldown < 2 or size > 2
                                or any(self.threats[h.mouse.id][h.mouse.facing] >= h.mouse.hp for h in team)
                                or (e.pocket.coins < 2 and (
                                    len(hits) < 3 or e.equipment.armor or any(h.pre_cell_score for h in team)
                                ))
                                or any(h.mouse.immunityTurns for h in team)
                                or any(h.use_boost for h in team)):
                            continue
                        reserve = next((h for h in hits if not bits[h.mouse.id] & mask
                                        and h.damage + damage >= e.hp and not h.use_boost
                                        and not self.vulnerable_after_walk(h.mouse)), None)
                        if reserve is None:
                            continue
                        mask |= bits[reserve.mouse.id]
                    # Only a unique damage lead in the fatal phase scores.
                    # Rival damage is an upper bound: assume our team loses
                    # the strongest hit to armor, and rivals lose none.
                    outcomes = [effective([_strike_damage_facings(h.mouse.facing, f) for h in team],
                                          e.equipment.armor) for f in FACINGS]
                    robust = min(outcomes) >= e.hp
                    credit = sum(ours >= e.hp and ours > theirs
                                 for ours, theirs in zip(outcomes, rival_damage))
                    cost = sum(len(h.path) + h.pre_cell_score + 25 * h.use_boost + (100 - h.mouse.hp) // 10
                               - 2 * bool(h.mouse.equipment.armor) for h in team)
                    # Preserve a second independent kill before spending an
                    # extra direction to cover a turn, tie or stolen kill.
                    quality = (value(e) + 60 * robust + 17 * credit + 40 * bool(e.dashCooldown)
                               + 40 * (damage > rival_best)
                               - 8 * size - cost) if lethal else 1
                    choices.append((mask, stops, (int(lethal), quality), team))
            if choices:
                options.append(choices)

        # Seven mice bound the mask space. Include stop cells so neighbouring
        # targets cannot silently steal the same landing from each other.
        def feasible(plan):
            (_, stops), (_, volley) = plan
            leaving = {h.mouse.id for h in volley}
            return all(p not in origins or origins[p] in leaving for p in stops)

        empty = ((0, frozenset()), ((0, 0), ()))
        plans = dict([empty])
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
                ranked = sorted(plans.items(), key=lambda item: item[1][0], reverse=True)
                # Retain at least one plan that doesn't depend on a future
                # dash freeing an ally's origin, even under the time limit.
                fallback = next(filter(feasible, ranked))
                plans = dict(ranked[:254] + [fallback, empty])

        _, (_, chosen) = max(filter(feasible, plans.items()), key=lambda item: item[1][0])
        return {h.mouse.id: h for h in sorted(chosen, key=lambda h: h.damage)}

    def spawn_door(self) -> tuple[Coord, Coord] | None:
        """Identify the 3x3 starting room and its single outward direction."""
        if len(self.starts) < 5 or any(m.immunityTurns for m in self.state.mice):
            return None
        for x, y in sorted(self.starts | {q for p in self.starts for q in neighbors(p)}):
            room = {(x + i, y + j) for i in (-1, 0, 1) for j in (-1, 0, 1)}
            if len(room & self.starts) < 5 or not room <= self.floor:
                continue
            doors = [(dx, dy) for dx, dy in neighbors((0, 0))
                     if (x + 2*dx, y + 2*dy) in self.floor]
            if not doors:
                # The initial upward view can hide a south-facing door.
                doors = [(dx, dy) for dx, dy in neighbors((0, 0))
                         if self.unknown((x + 2*dx, y + 2*dy))]
            if len(doors) == 1:
                self.world.current_wave_spawn_cells.update(room)
                return (x, y), doors[0]
        return None

    def depart(self, m: Mouse, door: tuple[Coord, Coord], wing: int) -> list[Coord]:
        # Only endpoints are exclusive. All seven can cross the same throat.
        (x, y), (dx, dy) = door
        queue = deque([(m.pos, [])])
        seen = {m.pos}
        best, result = 0, []
        while queue and time.monotonic() < self.deadline:
            p, path = queue.popleft()
            for q in neighbors(p):
                if q in seen or q in self.blocked or q in self.hot:
                    continue
                seen.add(q)
                forward = (q[0] - x) * dx + (q[1] - y) * dy
                side = (q[1] - y) * dx - (q[0] - x) * dy
                fog = q not in self.floor
                if fog and (side or forward < 2 or not self.unknown(q) or p in self.reserved):
                    continue
                steps = path + [q]
                if not fog and len(steps) < m.speed:
                    queue.append((q, steps))
                if (forward < 2 or q in self.reserved or q in self.next_balls
                        or q in self.expiring or (len(steps) > 1 and forward == 2)):
                    continue
                # Move beyond the doorway, spreading the two packs to either side.
                score = 12 * forward + 8 * abs(side) + 3 * wing * side - 6 * fog
                if score > best:
                    best, result = score, steps
        return result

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
                if not fog and q in self.world.dead_ends:
                    continue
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
              evade: bool, sweep: set[Coord], attacking: bool = False) -> list[Coord]:
        forbidden = self.world.current_wave_spawn_cells if m.id in self.world.left_spawn_mice else ()
        start = m.pos
        dist = self.distance_field(goal)
        danger = start in self.balls or start in self.hot or start in self.next_balls
        fresh = m.id not in self.world.left_spawn_mice
        # A walk is resolved after enemy dashes. Plan the landing with
        # the HP that would remain after getting hit at the starting cell.
        hp = max(1, m.hp - self.threats[m.id][m.facing])
        weak = self.vulnerable_after_walk(m) and not m.equipment.armor
        protected = m.immunityTurns > 1
        prey = self.prey
        # A local breadth-first search keeps the step limit independent of risk.
        queue = deque([(start, [], 0)])
        costs = {start: 0}
        best, path = math.inf, []
        dead_ends = self.world.dead_ends
        goal_in_dead_end = goal in dead_ends
        while queue and time.monotonic() < self.deadline:
            p, route, risk = queue.popleft()
            for q in neighbors(p):
                if q in forbidden or q in self.blocked or q in self.hot:
                    continue
                if q in self.probing and not (danger or evade or attacking):
                    continue
                fog = q not in self.floor
                if fog and (not (point or fresh) or not self.unknown(q) or p in self.reserved):
                    continue
                if m.hp <= 50 and not m.equipment.cap and q in self.world.bags:
                    continue
                extra = 0.0
                if q in self.enemies:
                    extra += 10
                elif q not in self.safe and not danger:
                    if point or fresh:
                        extra = .3
                    elif m.hp <= 50 and not m.equipment.cap:
                        extra = 7.0 if evade else 85.0
                    elif attacking and not evade:
                        extra = 6.0
                    else:
                        extra = 5.0 if evade or manhattan(start, goal) > 10 else 16.0
                if q in dead_ends and not goal_in_dead_end:
                    extra += 45.0
                cost = risk + 1 + extra + 2 * (q in self.probing)
                previous = costs.get(q, math.inf)
                # Equal paths can end facing different ways. Score both
                # landings for an ambush, expand the cell only once.
                if cost > previous or (cost == previous and not (facing or prey)):
                    continue
                costs[q] = cost
                candidate = route + [q]
                if cost < previous and not fog and len(candidate) < m.speed:
                    queue.append((q, candidate, cost))
                if q in self.reserved or q in self.next_balls or q in self.expiring:
                    continue
                final = vec_to_facing(q[0] - p[0], q[1] - p[1], self.world.y_up_sign)
                remaining = dist.get(q, 4 + manhattan(q, goal))
                score = (4 if evade else 10) * remaining + cost + 12 * self.world.recent_positions[m.id].count(q)
                if facing and final == facing:
                    score -= 45 if remaining <= 3 else 12
                slots, nearest = self.danger_at(q)
                if not protected:
                    # At 20 HP even a frontal hit is fatal. A turn next
                    # tick cannot rescue a mouse left in that position.
                    if slots:
                        damage = effective([_strike_damage_facings(d, final) for d in slots], m.equipment.armor)
                        score += 2 * damage + 180 * (damage >= hp)
                        if weak:
                            score += 240 if hp > 20 else 460
                    if evade or weak:
                        score += (24 if weak else 9) * max(0, 16 - nearest)
                    elif hp < 100:
                        score += 8 * max(0, 12 - nearest)
                    elif nearest < 8:
                        score += 4 * (8 - nearest)
                    if self.lost:
                        gap = min(manhattan(q, old) for old in self.lost)
                        score += (14 if weak else 4) * max(0, 16 - gap)
                if self.support and (prey or evade):
                    gap = min(manhattan(q, ally) for ally in self.support)
                    score += 26 * max(0, gap - 7)
                if prey and m.dashCooldown <= 1 and m.immunityTurns <= 2:
                    # Favour a final step facing the prey. Actual dashes still require seenBy.
                    dx, dy = dir_vec(final, self.world.y_up_sign)
                    tx, ty = prey.pos
                    if (tx - q[0]) * dx + (ty - q[1]) * dy >= 0 and manhattan(q, (tx - dx, ty - dy)) <= m.dash_range:
                        score -= 48 + 28 * (_strike_damage_facings(final, prey.facing) >= prey.hp)
                        if facing == final:
                            score -= 30
                if evade:
                    score -= 1.5 * len(candidate)
                if q in sweep and (m.hp > 50 or m.equipment.cap) and (m.id, q) not in self.world.ignored_bags_by_mouse:
                    score -= 280
                if q in self.world.cheese and m.pocket.cheese < m.max_cheese:
                    score -= 210 if weak else 140
                if q in self.world.bags and (m.id, q) not in self.world.ignored_bags_by_mouse:
                    score -= 75
                if q in self.world.coins and m.pocket.coins < m.max_coins:
                    score -= 20
                if score < best:
                    best, path = score, candidate
        return path


class HuntStrategy:
    def __init__(self, total_turns: int = 900, explicit_center: Coord | None = None):
        self.total_turns = total_turns
        self.world = WorldMemory(explicit_center=explicit_center, delivery_mode=True)
        self.center = explicit_center
        self.door: tuple[Coord, Coord] | None = None
        self.groups: dict[str, int] = {}
        self.roles: dict[str, str] = {}
        self.rejoin: set[str] = set()
        self.pending: set[Coord] = set()
        self._idle_tail: int = 0
        self.last_contact: dict[str, EnemyMouse] = {}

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
            # CPython exposes an empty list to key functions during list.sort.
            members = tuple(team)
            team.sort(key=lambda m: (
                m.id in self.rejoin,
                -sum(manhattan(m.pos, o.pos) <= 12 for o in members if o.id != m.id),
                not m.equipment.cap,
                -m.hp,
                m.pocket.coins,
            ))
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
        if w.last_update_turn != state.turnNo - 1:
            self.last_contact.clear()
            self._idle_tail = 0
        w.update(state)
        cmd = CommandPlayer(roundId=state.roundId, turnNo=state.turnNo)
        if w.wave_respawned_this_turn or not state.mice:
            self.groups.clear()
            self.rejoin.clear()
            self.pending.clear()
            self.last_contact.clear()
            self._idle_tail = 0
        if not state.mice:
            return cmd

        turns_left = (
            turns_remaining_hint
            if turns_remaining_hint is not None
            else max(0, self.total_turns - state.turnNo)
        )
        board = HuntMap(w, state, deadline)
        # A lost contact is a risk for one more tick, not a valid dash
        # target. Ignore enemies known to still be on cooldown.
        visible_ids = {e.id for e in state.enemy}
        board.lost = [e.pos for e in self.last_contact.values()
                      if e.id not in visible_ids and e.dashCooldown <= 1
                      and w.enemy_last_seen_turn.get(e.id) == state.turnNo - 1
                      and e.pos not in self.pending]
        # A stationary -10 HP tick suggests spawn decay. In the replay
        # dashing at these targets cost cooldown without extra damage.
        board.sheltered = {e.id for e in state.enemy
                           if (prev := self.last_contact.get(e.id)) and prev.pos == e.pos
                           and prev.hp - e.hp == 10}
        self.last_contact = {e.id: e for e in state.enemy}
        teams = self.packs(state)
        if w.wave_respawned_this_turn:
            self.door = board.spawn_door()
        launching = [m for m in state.mice if self.door and m.id not in w.left_spawn_mice]
        attacks = board.combos(self.rejoin | {m.id for m in launching})

        # A recall also counts as a loss. Allow a full cooldown cycle
        # for a promising fight and time for a new wave after the 5-tick wait.
        if len(state.mice) > 2 or attacks or launching:
            self._idle_tail = 0
        else:
            self._idle_tail += 1
            crippled = all(m.hp <= 30 and not m.pocket.cheese for m in state.mice)
            nearby = [e for e in state.enemy if e.id not in board.sheltered
                      and any(manhattan(m.pos, e.pos) <= 12 for m in state.mice)]
            opening = any(e.hp <= 50 and not e.equipment.armor and e.immunityTurns <= 1
                          for e in nearby)
            patience = 2 if crippled and not nearby else 5 if crippled else 12
            if (self._idle_tail >= patience and turns_left > (40 if crippled else 65)
                    and not opening and not any(m.pocket.cheese or m.immunityTurns for m in state.mice)):
                return CommandPlayer(roundId=state.roundId, turnNo=state.turnNo, mice=[], recall=True)

        sweep = self.pending.intersection(w.bags)
        # A non-lethal opener must not hide a lost contact next turn.
        volleys: dict[str, list[int]] = {}
        for attack in attacks.values():
            volleys.setdefault(attack.enemy.id, []).append(attack.damage)
        self.pending = {e.pos for e in state.enemy if e.id in volleys
                        and effective(volleys[e.id], e.equipment.armor) >= e.hp}
        paths = {}
        actions = {}
        for mid, a in attacks.items():
            board.reserved.add(a.stop_cell)
            paths[mid] = a.path[:-1]
            actions[mid] = CommandMouse(id=mid, target=a.enemy.id, path=list(map(list, a.path)),
                                        boost=True if a.use_boost else None)
        if self.door and launching:
            (x, y), vector = self.door
            dx, dy = vector
            for m in sorted(launching, key=lambda a: (x - a.pos[0])*dx + (y - a.pos[1])*dy):
                board.reserved.discard(m.pos)
                path = board.depart(m, self.door, 1 if self.groups[m.id] else -1)
                if path:
                    paths[m.id] = path
                    actions[m.id] = CommandMouse(id=m.id, path=list(map(list, path)))
                    board.reserved.add(path[-1])
                    if path[-1] not in board.floor:
                        board.reserved.add(path[-2] if len(path) > 1 else m.pos)
                else:
                    board.reserved.add(m.pos)
                    actions[m.id] = CommandMouse(id=m.id, facing=vec_to_facing(*vector, w.y_up_sign))
        for m in state.mice:
            if m.id not in actions and (reflex := board.reflex(m)):
                actions[m.id] = reflex

        claimed_targets: set[str] = set()
        for g, pack in enumerate(teams):
            if all(m.id in actions for m in pack):
                continue
            point = pack[0]
            available = [m for m in pack if m.id not in self.rejoin]
            hunt_pool = [
                e for e in state.enemy
                if e.immunityTurns <= 2 and e.pos not in w.blocked_spawn_cells
                and e.id not in board.sheltered
            ]
            target = min(
                hunt_pool,
                key=lambda e: (
                    5 * manhattan(point.pos, e.pos)
                    - value(e)
                    + (80 if len(teams) > 1 and e.id in claimed_targets and len(hunt_pool) > 1 else 0)
                ),
                default=None,
            )
            if target is not None:
                if len(teams) > 1 and manhattan(point.pos, target.pos) > 28:
                    target = None
                else:
                    claimed_targets.add(target.id)
            nearby = [e for e in state.enemy if e.dashCooldown <= 1 and manhattan(e.pos, point.pos) <= 15]
            core = [m for m in available if manhattan(m.pos, point.pos) <= 12]
            # A small pack may still set up a safe shot on a lone
            # opponent whose dash cannot interrupt the approach.
            opening = (target and target.hp <= 50 and target.dashCooldown >= 1
                       and not target.equipment.armor and point.hp > 50
                       and all(e.id == target.id for e in nearby))
            evade = bool(nearby) and not opening and (len(core) <= 2 or len(nearby) > len(core))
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
            rally = False
            if tail and not evade and not target:
                # Close on the map can mean 50+ steps around a wall. Move
                # toward each other on the actual corridor without a leash
                # that punishes the first few steps of the detour.
                distances = board.distance_field(point.pos)
                nearest = min(tail, key=lambda a: distances.get(a.pos, math.inf))
                steps = distances.get(nearest.pos)
                if steps is not None and steps > 12:
                    goal = nearest.pos
                    rally = True
            slots: dict[str, str] = {}
            slot_goals: dict[str, Coord] = {}
            if target and not evade and manhattan(point.pos, target.pos) <= 16:
                # A side hit finishes 30 HP and a back + side pair finishes
                # 80. Do not assign the weakest frontal vector before both.
                axes = sorted(FACINGS, key=lambda f: -_strike_damage_facings(f, target.facing))
                ready = [m for m in available if m.id not in actions and m.dashCooldown <= 1]
                for f in axes:
                    dx, dy = dir_vec(f, w.y_up_sign)
                    stop = target.pos[0] - dx, target.pos[1] - dy
                    if stop not in board.floor or stop in board.blocked or stop in board.enemies or not ready:
                        continue
                    pick = min(ready, key=lambda m: (
                        (target.pos[0] - m.pos[0]) * dx + (target.pos[1] - m.pos[1]) * dy < 0,
                        manhattan(m.pos, stop) > m.dash_range,
                        m.facing != f, self.roles[m.id] != "FLANKER", manhattan(m.pos, stop),
                    ))
                    slots[pick.id] = f
                    pre_stop = stop[0] - dx, stop[1] - dy
                    slot_goals[pick.id] = (
                        pre_stop
                        if pick.pos != stop and pre_stop in board.floor and pre_stop not in board.blocked
                        else stop
                    )
                    ready.remove(pick)

            for m in pack:
                if m.id in actions:
                    continue
                board.reserved.discard(m.pos)
                facing = slots.get(m.id)
                danger = m.pos in board.balls or m.pos in board.hot or m.pos in board.next_balls
                regroup = m.id in self.rejoin or (m.id != point.id and manhattan(m.pos, point.pos) > 16)
                if regroup:
                    if m.id in self.rejoin:
                        dest = min(
                            (a.pos for a in state.mice if a.id != m.id and a.id not in self.rejoin),
                            key=lambda p: manhattan(m.pos, p),
                            default=goal,
                        )
                    else:
                        dest = point.pos
                elif m.id in slot_goals:
                    dest = slot_goals[m.id]
                elif target or m.id == point.id or evade:
                    dest = goal
                else:
                    # Non-scout followers march along the scout's trail rather than cutting into unverified floor.
                    dest = point.pos
                if facing:
                    dx, dy = dir_vec(facing, w.y_up_sign)
                if (facing and facing != m.facing and not danger and not regroup and target and m.hp > 50
                        and (target.pos[0] - m.pos[0])*dx + (target.pos[1] - m.pos[1])*dy >= 0
                        and manhattan(m.pos, target.pos) <= m.dash_range
                        and not board.threats[m.id][m.facing] and not board.threats[m.id][facing]):
                    actions[m.id] = CommandMouse(id=m.id, facing=facing)
                    board.reserved.add(m.pos)
                    continue
                board.support = [] if rally else [
                    paths[a.id][-1] if paths.get(a.id) else a.pos for a in core if a.id != m.id
                ]
                board.prey = target if not regroup else None
                local_danger = m.immunityTurns <= 1 and not m.equipment.armor and (
                    board.vulnerable_after_walk(m) or m.dashCooldown > 1 or (not board.support and not opening)
                ) and (board.danger_at(m.pos)[1] <= 15 or any(manhattan(m.pos, p) <= 12 for p in board.lost))
                path = board.route(
                    m, dest, self.roles[m.id] == "POINT", None if local_danger else facing,
                    evade or local_danger, sweep,
                    attacking=bool(target and manhattan(m.pos, target.pos) <= 18),
                )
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
