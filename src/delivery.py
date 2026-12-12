"""Cooperative exploration and delivery on a partially visible maze."""

from __future__ import annotations

import heapq
import math
from collections import deque

from .models import CommandMouse, CommandPlayer, Coord, Mouse, PlayerResponse
from .pathfinding import find_dash_path
from .strategy import plan_legal_dash
from .world import WorldMemory, dir_vec, manhattan, opposite_facing, to_coord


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
        self.targets: set[str] = set()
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
        self.blocked = self.active | self.balls | world.blocked_spawn_cells
        if all(m.id in world.left_spawn_mice for m in state.mice):
            self.blocked.update(world.current_wave_spawn_cells - self.starts)
        self.floor = world.walkable_cells - self.blocked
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

    def frontier(self, start: Coord) -> Coord | None:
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
        while queue and len(seen) < 6500:
            p, steps = queue.popleft()
            if steps > 64 and goal is not None:
                break
            for q in neighbors(p):
                if q in seen:
                    continue
                if q in self.floor:
                    seen.add(q)
                    queue.append((q, steps + 1))
                    continue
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
                score = steps + 2.4 * math.hypot(x - cx, y - cy) + 0.22 * manhattan(q, self.center) + shadow
                if score < best:
                    best, goal = score, q
        return goal

    def field(self, goals: set[Coord], starts: set[Coord]) -> dict[Coord, int]:
        """Reverse Dijkstra. A tested route is worth a small detour."""
        dist = {p: 0 for p in goals if p not in self.blocked}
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
            return 150 if m.hp <= 50 else (95 if not m.pocket.cheese else 50)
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
            reach = 9 + 2 * bool(enemy.equipment.boots) + 3 * bool(enemy.pocket.cheese)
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
        fragile = (m.hp <= 50 or m.pocket.coins > 0) and not m.equipment.cap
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
                    if q not in dist or q in forbidden or q in self.probing:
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
        if path[-1] not in self.floor:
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
            reach = 8 + 2 * bool(enemy.equipment.boots) + 3 * bool(enemy.pocket.cheese)
            if find_dash_path(
                enemy.pos, enemy.facing, m.pos, reach, self.floor, self.blocked, self.world.y_up_sign
            ):
                return opposite_facing(enemy.facing)
        return None

    def finish_enemy(self, m: Mouse, turns: int) -> CommandMouse | None:
        """Take inexpensive finishing hits without interrupting a delivery."""
        if m.immunityTurns or m.dashCooldown or m.pocket.coins or m.hp <= 50:
            return None
        distance = manhattan(m.pos, self.center)
        unreachable = distance > turns * 7 + 5
        for e in sorted(self.state.enemy, key=lambda e: (e.hp, -e.pocket.coins)):
            if e.hp > 50 or e.equipment.armor or e.immunityTurns or e.id in self.targets:
                continue
            attempt = plan_legal_dash(m, e, self.floor, self.blocked, y_up_sign=self.world.y_up_sign)
            if not attempt:
                continue
            path, _, damage, stop = attempt
            if damage < e.hp or stop in self.reserved or stop in self.next_balls:
                continue
            if not unreachable and (manhattan(stop, self.center) > distance or e.dashCooldown == 0):
                continue
            # Dashes resolve before walking; even a departing ally still
            # occupies its initial cell in this phase.
            if stop != m.pos and stop in self.starts:
                continue
            self.targets.add(e.id)
            return CommandMouse(id=m.id, path=[list(p) for p in path], target=e.id)
        return None


class DeliveryStrategy:
    def __init__(self, total_turns: int = 900, explicit_center: Coord | None = None):
        self.total_turns = total_turns
        self.center = explicit_center
        self.world = WorldMemory(explicit_center=explicit_center, delivery_mode=True)

    def decide(self, state: PlayerResponse, turns_remaining_hint: int | None = None) -> CommandPlayer:
        world = self.world
        if state.roundId != world.round_id:
            world.reset_for_round(state.roundId, self.center)
        world.update(state)
        command = CommandPlayer(roundId=state.roundId, turnNo=state.turnNo)
        if not state.mice:
            return command
        turns = max(
            1, self.total_turns - state.turnNo if turns_remaining_hint is None else turns_remaining_hint
        )
        board = TurnMap(world, state)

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
        starts = board.starts
        fields = [board.field(board.exits, starts)] if board.exits else []
        paths = {}
        for m in squad:
            board.reserved.discard(m.pos)
            dist = next(
                (
                    f
                    for f in fields
                    if m.pos in f or (m.pos in board.blocked and any(p in f for p in neighbors(m.pos)))
                ),
                None,
            )
            if dist is None:
                goal = board.frontier(m.pos)
                dist = board.field({goal}, starts) if goal is not None else {}
                fields.append(dist)
            path = board.walk(m, dist, turns)
            exiting = bool(path and path[-1] in board.exits)
            heal = m.pocket.cheese and m.hp <= 50 and m.pos not in board.balls
            action = CommandMouse(id=m.id)
            stop = m.pos
            guard = board.guard(m) if turns > 1 and m.pos not in board.balls else None
            if heal and (not exiting or guard):
                action.heal = 1
            elif guard:
                action.facing = guard
            else:
                dash = None if exiting else board.finish_enemy(m, turns)
                if dash:
                    action = dash
                    path = list(map(to_coord, dash.path or []))[:-1]
                if path:
                    if not dash:
                        board.reserve_walk(m.pos, path, m.speed)
                        action.path = [list(p) for p in path]
                    stop = path[-1]
                    board.trail.update(path)
                    paths[m.id] = path
            board.reserved.add(stop)
            command.mice.append(action)
        world.record_sent_commands(paths, state.turnNo)
        return command
