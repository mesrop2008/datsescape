"""Cooperative exploration and delivery on a partially visible maze."""

from __future__ import annotations

import heapq
import math
from collections import deque

from .models import MAX_SPEED, CommandMouse, CommandPlayer, Coord, Mouse, PlayerResponse
from .pathfinding import find_dash_path
from .strategy import (
    BotStrategy,
    DashCandidate,
    assign_surround_volley,
    classify_side_slot,
    plan_legal_dash,
)
from .world import WorldMemory, dir_vec, manhattan, opposite_facing


def neighbors(p: Coord) -> tuple[Coord, Coord, Coord, Coord]:
    x, y = p
    return (x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)


class TurnMap:
    """One destination and a shared cost-to-go field per connected group."""

    def __init__(self, world: WorldMemory, state: PlayerResponse):
        self.world = world
        self.state = state
        self.center = world.estimated_center or world.exit_point
        self.exits = world.confirmed_exits
        self.enemies = {e.pos for e in state.enemy}
        # Results arrive on N+1. The replay contains hits on the same
        # square five turns apart, so leave one turn of safety margin.
        self.starts = {m.pos for m in state.mice}
        self.active = {p for p, seen in world.known_trap_turns.items() if state.turnNo >= seen + 4}
        self.expiring = {p for p, seen in world.known_trap_turns.items() if state.turnNo == seen + 3}
        self.jammed = any(world.collision_streak.get(m.id, 0) for m in state.mice)
        self.probing: set[Coord] = set()
        self.balls: set[Coord] = set()
        self.next_balls: set[Coord] = set()
        for ball in world.tracked_balls:
            # Only the first six steps block the whole path. The next six
            # are a reason to avoid ending here, not a reason to block a lane.
            pos, facing = ball.pos, ball.facing
            self.balls.add(pos)
            for step in range(12):
                pos, facing = world._advance_ball_pos(pos, facing, 1)
                (self.balls if step < 6 else self.next_balls).add(pos)
        self.blocked = self.active | world.blocked_spawn_cells
        if all(m.id in world.left_spawn_mice for m in state.mice):
            self.blocked.update(world.current_wave_spawn_cells - self.starts)
        # A moving ball may temporarily seal a doorway. Keep the route on
        # the structural map and check the actual steps against the ball.
        self.floor = world.walkable_cells - self.blocked
        self.blocked.update(self.balls)
        self.portals: set[Coord] = set()
        self.safe = world.verified_safe_cells | (world.known_trap_turns.keys() - self.active)
        self.reserved = self.enemies | self.starts
        self.trail: set[Coord] = set()
        self.width, self.height = world.map_size or (10**6, 10**6)

    def unknown(self, p: Coord) -> bool:
        return (
            0 <= p[0] < self.width
            and 0 <= p[1] < self.height
            and p not in self.world.known_cells
            and p not in self.blocked
        )

    def frontier(self, start: Coord, stalled: bool = False, avoid: Coord | None = None) -> Coord | None:
        """Search through real corridors, allowing the route to start outwards.

        Only the last step may enter fog. Once probed, a wall can never be a
        frontier again. This also works when a mouse must retrace a long cul-de-sac.
        """
        cx, cy = self.center
        queue = deque([(start, 0)])
        seen = {start}
        best = math.inf
        goal = None
        walls = self.world.walls
        portals = {}
        while queue and len(seen) < 8500:
            p, steps = queue.popleft()
            if steps > (320 if stalled else 96) and goal is not None:
                break
            for q in neighbors(p):
                if q in seen:
                    continue
                if q in self.floor:
                    seen.add(q)
                    queue.append((q, steps + 1))
                    continue
                # Results are reported one turn after the trigger.
                if (
                    stalled
                    and q in self.world.known_teleports
                    and q in self.active
                    and self.state.turnNo >= self.world.known_trap_turns[q] + 5
                    and q not in self.balls
                ):
                    portals.setdefault(q, steps)
                if not self.unknown(q):
                    continue
                x, y = q
                dx, dy = x - p[0], y - p[1]
                # Prefer a gap in a wall or an open corridor to probing
                # the unseen continuation of a solid wall.
                side_a, side_b = (x - dy, y + dx), (x + dy, y - dx)
                shadow = 4 * ((side_a in walls) + (side_b in walls))
                if (x + dx, y + dy) in walls:
                    shadow += 4
                if side_a in self.floor or side_b in self.floor:
                    shadow -= 2
                radial = math.hypot(x - cx, y - cy)
                score = steps + (5.5 if stalled else 2.4) * radial + 0.22 * manhattan(q, self.center) + shadow
                if stalled:
                    # Probe gaps facing another visible corridor before the
                    # numerous partially visible side walls in old branches.
                    if (x + dx, y + dy) in self.floor:
                        score -= 12
                    score += 3 * shadow
                if avoid is not None:
                    score += 4 * max(0, 20 - manhattan(q, avoid))
                if score < best:
                    best, goal = score, q
        for entry, steps in portals.items():
            landing = self.world.teleport_all_links.get(entry)
            if not landing or landing in seen or landing not in self.floor:
                continue
            # A previous jump reveals a possible way across a sealed wall.
            # The landing is random. Never encode it as a walkable edge.
            region = {landing}
            todo = deque([landing])
            while todo and len(region) < 300:
                for q in neighbors(todo.popleft()):
                    if q in self.floor and q not in region:
                        region.add(q)
                        todo.append(q)
            inner = min(math.dist(p, self.center) for p in region)
            if inner + 10 > math.dist(entry, self.center) or region & seen:
                continue
            score = steps + 5.5 * inner + 0.22 * manhattan(entry, self.center) + 30
            if score < best:
                best, goal = score, entry
        if goal in portals:
            self.portals.add(goal)
        return goal

    def field(self, goals: set[Coord], starts: set[Coord]) -> dict[Coord, int]:
        """Reverse Dijkstra. A tested route is worth a small detour."""
        dist = {p: 0 for p in goals if p not in self.blocked or p in self.portals}
        queue = [(0, p) for p in dist]
        heapq.heapify(queue)
        pending = starts.copy()
        stop_at = math.inf
        while queue and len(dist) < 9000:
            value, p = heapq.heappop(queue)
            if value > stop_at:
                break
            if value != dist[p]:
                continue
            pending.discard(p)
            if not pending and stop_at == math.inf:
                stop_at = value + 18
            cost = value + (10 if p in self.safe else 16)
            if p in self.enemies:
                cost += 15
            for q in neighbors(p):
                if q in self.floor and cost < dist.get(q, math.inf):
                    dist[q] = cost
                    heapq.heappush(queue, (cost, q))
        return dist

    def loot_value(self, m: Mouse, p: Coord) -> int:
        if p == m.pos:
            return 0
        w = self.world
        bag = w.bags.get(p)
        can_take = m.pocket.coins < m.max_coins
        if can_take and (p in w.coins or (bag and bag.coins)):
            return 135
        if m.pocket.cheese < m.max_cheese and (p in w.cheese or (bag and bag.cheese)):
            return 150 if m.hp <= 75 else (95 if not m.pocket.cheese else 50)
        if bag and (m.id, p) not in w.ignored_bags_by_mouse:
            if any(
                getattr(bag, k) and not getattr(m.equipment, k) for k in ("cap", "boots", "armor", "belt")
            ):
                return 105
            if p not in w.checked_mystery_bags and can_take:
                return 105
        return 0

    def threat(self, m: Mouse, p: Coord) -> int:
        if m.immunityTurns > 1 or m.equipment.armor:
            return 0
        danger = 0
        for enemy in self.state.enemy:
            if enemy.dashCooldown > 1:
                continue
            d = manhattan(p, enemy.pos)
            reach = enemy.max_dash + 1
            if d > reach:
                continue
            fx, fy = dir_vec(enemy.facing, self.world.y_up_sign)
            if (p[0] - enemy.pos[0]) * fx + (p[1] - enemy.pos[1]) * fy >= 0:
                danger += 8 + (reach - d) * (4 if m.pocket.coins or m.hp <= 50 else 2)
        return min(danger, 100)

    def walk(self, m: Mouse, dist: dict[Coord, int], turns: int) -> list[Coord]:
        """Enumerate legal endpoints, minimizing risk along each entire path."""
        start = m.pos
        forbidden = self.world.current_wave_spawn_cells if m.id in self.world.left_spawn_mice else ()
        fragile = (m.hp <= 75 or m.pocket.coins > 0) and not m.equipment.cap
        recent = self.world.recent_positions[m.id]
        # Skip a detour if even a direct trip would use the remaining turns.
        urgent = manhattan(start, self.center) + 10 >= turns * m.speed
        best = math.inf
        path: list[Coord] = []
        # Unit-length layers preserve the speed bound even on a risky short
        # route with a longer, safe alternative to the same destination.
        layer = {start: (0, [])}
        cheapest = {start: 0}
        for _ in range(m.speed):
            following: dict[Coord, tuple[int, list[Coord]]] = {}
            for p, (risk, route) in layer.items():
                for q in neighbors(p):
                    if q not in dist or q in forbidden or q in self.probing or q in self.balls:
                        continue
                    blind = q not in self.floor
                    if blind and p != start and p in self.reserved:
                        continue
                    extra = 0 if q in self.safe else (12 if fragile else 4)
                    if q in self.trail:
                        extra = 0
                    cost = risk + extra + 1
                    if cost >= cheapest.get(q, math.inf):
                        continue
                    cheapest[q] = cost
                    candidate = route + [q]
                    if not blind:
                        following[q] = (cost, candidate)
                    if q in self.reserved or q in self.expiring:
                        continue
                    score = dist[q] + cost
                    if q in self.exits:
                        score -= 10000
                    else:
                        score += 160 if q in self.next_balls else 0
                        score += self.threat(m, q)
                        score += 3 * recent.count(q)
                        if not urgent:
                            score -= self.loot_value(m, q)
                    if score < best:
                        best, path = score, candidate
            layer = following
            if not layer:
                break
        return path

    def reserve_walk(self, start: Coord, path: list[Coord], speed: int) -> None:
        # An unknown hatch can truncate multiple routes to the same cell.
        # After collisions let just one mouse test each unverified segment.
        if self.jammed:
            self.probing.update(p for p in path if p not in self.safe)
        # A probe into a blind tunnel may keep walking straight. The server
        # truncates at the first wall; reserve each possible stopping point.
        if path[-1] not in self.floor and path[-1] not in self.portals:
            last = path[-2] if len(path) > 1 else start
            dx, dy = path[-1][0] - last[0], path[-1][1] - last[1]
            self.reserved.add(last)
            while len(path) < speed:
                nxt = path[-1][0] + dx, path[-1][1] + dy
                if not self.unknown(nxt) or nxt in self.reserved:
                    break
                self.reserved.add(path[-1])
                path.append(nxt)

    def guard(self, m: Mouse) -> str | None:
        """Turn before a potentially lethal hit. Walking resolves too late."""
        if m.immunityTurns or m.equipment.armor or not 20 < m.hp <= 50:
            return None
        for enemy in self.state.enemy:
            if enemy.dashCooldown or enemy.facing == opposite_facing(m.facing):
                continue
            damage = 50 if enemy.facing == m.facing else 30
            fx, fy = dir_vec(enemy.facing, self.world.y_up_sign)
            if damage < m.hp or (m.pos[0] - enemy.pos[0]) * fx + (m.pos[1] - enemy.pos[1]) * fy < 0:
                continue
            reach = enemy.max_dash
            if find_dash_path(
                enemy.pos, enemy.facing, m.pos, reach, self.floor, self.blocked, self.world.y_up_sign
            ):
                return opposite_facing(enemy.facing)
        return None

    def volleys(self, turns: int) -> dict[str, DashCandidate]:
        """Combine lethal hits on the route without sending couriers into a fight."""
        attacks = {}
        occupied = set()
        ready = [e for e in self.state.enemy if not e.dashCooldown]
        for e in sorted(self.state.enemy, key=lambda e: (e.hp, -e.pocket.coins)):
            if e.immunityTurns or not e.seenBy:
                continue
            candidates = []
            for m in self.state.mice:
                if m.id in attacks or m.immunityTurns or m.pocket.coins or m.hp <= 50:
                    continue
                if m.hp <= 75 and m.pocket.cheese:
                    continue
                if any(manhattan(m.pos, p) <= m.speed for p in self.exits):
                    continue
                attempt = plan_legal_dash(m, e, self.floor, self.blocked, y_up_sign=self.world.y_up_sign)
                if not attempt:
                    continue
                path, boost, damage, stop = attempt
                if stop in self.enemies or stop in self.next_balls or stop in self.expiring:
                    continue
                if stop != m.pos and stop in self.starts:
                    continue
                distance = manhattan(m.pos, self.center)
                if distance <= turns * MAX_SPEED + 5 and manhattan(stop, self.center) > distance:
                    continue
                candidates.append(
                    DashCandidate(
                        m,
                        e,
                        path,
                        stop,
                        damage,
                        boost,
                        0,
                        classify_side_slot(m.facing, e.facing, self.world.y_up_sign),
                    )
                )
            chosen = assign_surround_volley(
                e,
                candidates,
                occupied,
                set(attacks),
                ready,
                n_alive_mice=len(self.state.mice),
                enemy_cells=self.enemies,
            )
            if (
                e.equipment.armor
                and chosen
                and sum(d.damage for d in chosen) - max(d.damage for d in chosen) < e.hp
            ):
                continue
            for dc in chosen:
                attacks[dc.mouse.id] = dc
                occupied.add(dc.stop_cell)
        self.reserved.update(occupied)
        return attacks


class DeliveryStrategy:
    def __init__(self, total_turns: int = 900, explicit_center: Coord | None = None):
        self.total_turns = total_turns
        self.center = explicit_center
        self.world = WorldMemory(explicit_center=explicit_center, delivery_mode=True)
        self.progress: dict[str, tuple[float, int]] = {}
        self.patrol: BotStrategy | None = None

    def decide(self, state: PlayerResponse, turns_remaining_hint: int | None = None) -> CommandPlayer:
        world = self.world
        if state.roundId != world.round_id:
            world.reset_for_round(state.roundId, self.center)
            self.patrol = None
        if self.patrol and state.mice:
            return self.patrol.decide(state, turns_remaining_hint)
        world.update(state)
        command = CommandPlayer(roundId=state.roundId, turnNo=state.turnNo)
        if not state.mice:
            self.patrol = None
            return command
        turns = max(
            1, self.total_turns - state.turnNo if turns_remaining_hint is None else turns_remaining_hint
        )
        board = TurnMap(world, state)
        if world.wave_respawned_this_turn:
            self.progress.clear()
            # Only switch at the start of a fresh expedition. Even a
            # straight dash-free route with boots would miss the deadline.
            nearest = min(manhattan(m.pos, board.center) for m in state.mice)
            if (
                nearest > MAX_SPEED * turns + 5
                and len(state.mice) >= 5
                and all(
                    manhattan(m.pos, exit_cell) > MAX_SPEED * turns
                    for m in state.mice
                    for exit_cell in board.exits
                )
                and not any(m.pocket.coins for m in state.mice)
            ):
                self.patrol = BotStrategy(self.total_turns, self.center, enable_ring_runner=True)
                return self.patrol.decide(state, turns)

        stalled = set()
        for mouse in state.mice:
            radius = math.dist(mouse.pos, board.center)
            best, since = self.progress.setdefault(mouse.id, (radius, state.turnNo))
            if radius <= best - 6:
                self.progress[mouse.id] = radius, state.turnNo
            elif state.turnNo - since >= 12:
                stalled.add(mouse.id)

        # Keep one route for the whole group. A healthy mouse without cargo
        # takes first choice of the new cells, even a few steps behind.
        def priority(m: Mouse) -> float:
            return (
                math.dist(m.pos, board.center)
                + 4 * min(2, m.pocket.coins)
                + 6 * (m.hp <= 50)
                - 4 * bool(m.equipment.cap)
            )

        squad = sorted(state.mice, key=priority)
        attacks = board.volleys(turns)
        starts = board.starts
        fields = [board.field(board.exits, starts)] if board.exits else []
        main_goal = None
        scout = (
            next(
                (m for m in squad[1:] if m.id in stalled and m.hp > 50 and m.pocket.coins <= 1),
                None,
            )
            if len(squad) >= 4
            else None
        )
        paths = {}
        for m in squad:
            if m.id in attacks:
                hit = attacks[m.id]
                paths[m.id] = hit.path[:-1]
                command.mice.append(
                    CommandMouse(id=m.id, target=hit.enemy.id, path=[list(p) for p in hit.path])
                )
                continue
            board.reserved.discard(m.pos)
            dist = next(
                (
                    f
                    for f in fields
                    if m.pos in f or (m.pos in board.blocked and any(p in f for p in neighbors(m.pos)))
                ),
                None,
            )
            if m is scout and main_goal and not board.exits:
                alternative = board.frontier(m.pos, stalled=True, avoid=main_goal)
                if alternative and manhattan(alternative, main_goal) > 10:
                    dist = board.field({alternative}, {m.pos})
            if dist is None:
                goal = board.frontier(m.pos, stalled=m.id in stalled)
                main_goal = main_goal or goal
                dist = board.field({goal}, starts) if goal is not None else {}
                fields.append(dist)
            path = board.walk(m, dist, turns)
            exiting = bool(path and path[-1] in board.exits)
            # A ball deals 75 damage. Stop at 100 rather than leaving
            # a loaded courier at exactly 75 with spare cheese.
            heal = m.pocket.cheese and m.hp <= 75
            action = CommandMouse(id=m.id)
            stop = m.pos
            guard = board.guard(m) if turns > 1 and m.pos not in board.balls else None
            if heal and (not exiting or guard):
                action.heal = min(m.pocket.cheese, 2 if m.hp <= 25 else 1)
            elif guard:
                action.facing = guard
            elif path:
                board.reserve_walk(m.pos, path, m.speed)
                action.path = [list(p) for p in path]
                stop = path[-1]
                board.trail.update(path)
                paths[m.id] = path
            board.reserved.add(stop)
            command.mice.append(action)
        world.record_sent_commands(paths, state.turnNo)
        return command
