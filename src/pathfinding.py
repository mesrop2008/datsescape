"""Grid pathfinding: connected component BFS, weighted local Dijkstra, weighted A* with dead_ends & step reservations."""

from __future__ import annotations

import heapq
from collections import deque
from dataclasses import dataclass
from typing import Iterable, Optional

from .models import MAX_SPEED, Coord
from .world import dir_vec, manhattan

ORTHO_DIRS: tuple[Coord, ...] = ((1, 0), (-1, 0), (0, 1), (0, -1))


def reachable_component(
    start: Coord,
    walkable: set[Coord],
    blocked: set[Coord],
    teleport_links: Optional[dict[Coord, Coord]] = None,
    extra_walkable: Optional[set[Coord]] = None,
) -> set[Coord]:
    """Return the connected component of `known` walkable cells reachable from `start`."""
    visited: set[Coord] = {start}
    queue: deque[Coord] = deque([start])
    while queue:
        cur = queue.popleft()
        cx, cy = cur
        for dx, dy in ORTHO_DIRS:
            nxt = (cx + dx, cy + dy)
            if nxt in visited or nxt in blocked:
                continue
            if nxt not in walkable and (extra_walkable is None or nxt not in extra_walkable):
                continue
            visited.add(nxt)
            queue.append(nxt)
        if teleport_links and cur in teleport_links and cur != start:
            dest = teleport_links[cur]
            if dest not in visited and dest not in blocked and (
                dest in walkable or (extra_walkable is not None and dest in extra_walkable)
            ):
                visited.add(dest)
                queue.append(dest)
    return visited


@dataclass
class LocalScanResult:
    """Result of a bounded weighted scan around a mouse position."""

    start: Coord
    dist: dict[Coord, int]
    cost: dict[Coord, float]
    parent: dict[Coord, Coord]
    visited_order: list[Coord]

    def reconstruct(self, target: Coord) -> list[Coord]:
        """Reconstruct orthogonal steps up to target (or up to first teleport shortcut entry)."""
        if target == self.start or target not in self.dist:
            return []
        raw: list[Coord] = []
        cur = target
        parent = self.parent
        start = self.start
        while cur != start:
            raw.append(cur)
            cur = parent[cur]
        raw.reverse()
        out: list[Coord] = []
        prev = start
        for cell in raw:
            if abs(cell[0] - prev[0]) + abs(cell[1] - prev[1]) != 1:
                break
            out.append(cell)
            prev = cell
        return out


def local_bfs_scan(
    start: Coord,
    walkable: set[Coord],
    blocked: set[Coord],
    max_radius: int = 20,
    max_nodes: int = 700,
    extra_walkable: Optional[set[Coord]] = None,
    verified_safe: Optional[set[Coord]] = None,
    unverified_cost: float = 1.0,
    teleport_links: Optional[dict[Coord, Coord]] = None,
    dead_ends: Optional[set[Coord]] = None,
    dead_end_cost: float = 45.0,
    reserved_steps: Optional[set[tuple[int, Coord]]] = None,
    reserved_ends: Optional[set[Coord]] = None,
    reserved_edges: Optional[set[tuple[int, Coord, Coord]]] = None,
    reserved_end_max_step: int = 10,
) -> LocalScanResult:
    """Weighted bounded scan (radius <= max_radius, <= max_nodes) over known walkable cells."""
    dist: dict[Coord, int] = {start: 0}
    cost_map: dict[Coord, float] = {start: 0.0}
    parent: dict[Coord, Coord] = {}
    order: list[Coord] = []
    use_weights = (
        (verified_safe is not None and unverified_cost > 1.001)
        or bool(dead_ends)
        or bool(reserved_steps)
        or bool(reserved_ends)
        or bool(reserved_edges)
    )

    if not use_weights:
        queue: deque[Coord] = deque([start])
        while queue and len(order) < max_nodes:
            cur = queue.popleft()
            order.append(cur)
            cur_d = dist[cur]
            if cur_d >= max_radius:
                continue
            cx, cy = cur
            nxt_cost = float(cur_d + 1)
            for dx, dy in ORTHO_DIRS:
                nxt = (cx + dx, cy + dy)
                if nxt in dist or nxt in blocked:
                    continue
                if nxt not in walkable and (extra_walkable is None or nxt not in extra_walkable):
                    continue
                dist[nxt] = cur_d + 1
                cost_map[nxt] = nxt_cost
                parent[nxt] = cur
                queue.append(nxt)
            if teleport_links and cur in teleport_links and cur != start:
                dest = teleport_links[cur]
                if dest not in dist and dest not in blocked and (
                    dest in walkable or (extra_walkable is not None and dest in extra_walkable)
                ):
                    dist[dest] = cur_d + 1
                    cost_map[dest] = nxt_cost
                    parent[dest] = cur
                    queue.append(dest)
        return LocalScanResult(
            start=start, dist=dist, cost=cost_map, parent=parent, visited_order=order
        )

    closed: set[Coord] = set()
    heap: list[tuple[float, int, Coord]] = [(0.0, 0, start)]
    counter = 0
    has_unv_pen = verified_safe is not None and unverified_cost > 1.001

    while heap and len(order) < max_nodes:
        cur_c, _, cur = heapq.heappop(heap)
        if cur in closed:
            continue
        closed.add(cur)
        order.append(cur)
        cur_d = dist[cur]
        if cur_d >= max_radius:
            continue

        cur_in_dead = dead_ends is not None and cur in dead_ends
        nxt_step = cur_d + 1
        cx, cy = cur
        for dx, dy in ORTHO_DIRS:
            nxt = (cx + dx, cy + dy)
            if nxt in closed or nxt in blocked:
                continue
            if nxt not in walkable and (extra_walkable is None or nxt not in extra_walkable):
                continue
            step_w = unverified_cost if (has_unv_pen and nxt not in verified_safe) else 1.0
            if dead_ends and nxt in dead_ends:
                step_w += 1.0 if cur_in_dead else dead_end_cost
            if nxt_step <= reserved_end_max_step:
                if reserved_steps and (nxt_step, nxt) in reserved_steps:
                    step_w += 35.0
                if reserved_edges and (nxt_step, cur, nxt) in reserved_edges:
                    step_w += 40.0
                if reserved_ends and nxt in reserved_ends:
                    step_w += 65.0
            nxt_c = cur_c + step_w
            if nxt_c < cost_map.get(nxt, float("inf")):
                cost_map[nxt] = nxt_c
                dist[nxt] = nxt_step
                parent[nxt] = cur
                counter += 1
                heapq.heappush(heap, (nxt_c, counter, nxt))

        if teleport_links and cur in teleport_links and cur != start:
            dest = teleport_links[cur]
            if dest not in closed and dest not in blocked and (
                dest in walkable or (extra_walkable is not None and dest in extra_walkable)
            ):
                step_w = 1.0
                if dead_ends and dest in dead_ends:
                    step_w += dead_end_cost
                nxt_c = cur_c + step_w
                if nxt_c < cost_map.get(dest, float("inf")):
                    cost_map[dest] = nxt_c
                    dist[dest] = nxt_step
                    parent[dest] = cur
                    counter += 1
                    heapq.heappush(heap, (nxt_c, counter, dest))

    return LocalScanResult(
        start=start,
        dist=dist,
        cost=cost_map,
        parent=parent,
        visited_order=order,
    )


def astar_to_any(
    start: Coord,
    goals: Iterable[Coord],
    walkable: set[Coord],
    blocked: set[Coord],
    allow_unknown: bool = False,
    unknown_cost: float = 2.5,
    danger_cells: Optional[set[Coord]] = None,
    danger_cost: float = 250.0,
    verified_safe: Optional[set[Coord]] = None,
    unverified_cost: float = 1.0,
    teleport_links: Optional[dict[Coord, Coord]] = None,
    dead_ends: Optional[set[Coord]] = None,
    dead_end_cost: float = 45.0,
    reserved_steps: Optional[set[tuple[int, Coord]]] = None,
    reserved_ends: Optional[set[Coord]] = None,
    step_penalties: Optional[dict[Coord, float]] = None,
    outward_from: Optional[Coord] = None,
    outward_penalty: float = 0.0,
    max_expansions: int = 2500,
    heuristic_weight: float = 1.0,
    reserved_end_max_step: int = 10,
    reserved_edges: Optional[set[tuple[int, Coord, Coord]]] = None,
) -> Optional[list[Coord]]:
    """Weighted A* strictly inside walkable (unless allow_unknown=True), with dead_ends, teleports & step conflicts."""
    goal_set = set(goals)
    if not goal_set:
        return None
    if start in goal_set:
        return []

    danger = danger_cells or ()
    sx, sy = start
    sample_goals = list(goal_set)
    if len(sample_goals) > 6:
        sample_goals.sort(key=lambda g: abs(sx - g[0]) + abs(sy - g[1]))
        sample_goals = sample_goals[:6]

    n_goals = len(sample_goals)
    gx, gy = sample_goals[0]
    if n_goals == 1:
        start_h = abs(sx - gx) + abs(sy - gy)
    else:
        start_h = min(abs(sx - x) + abs(sy - y) for x, y in sample_goals)

    has_teleports = bool(teleport_links)
    use_weights = verified_safe is not None and unverified_cost > 1.001

    open_heap: list[tuple[float, int, Coord]] = [(float(start_h), 0, start)]
    counter = 0
    g_score: dict[Coord, float] = {start: 0.0}
    hop_depth: dict[Coord, int] = {start: 0}
    came_from: dict[Coord, Coord] = {}
    closed: set[Coord] = set()
    expansions = 0

    cx0, cy0 = outward_from if outward_from is not None else (0, 0)
    g1x, g1y = sample_goals[1] if n_goals > 1 else (gx, gy)
    g2x, g2y = sample_goals[2] if n_goals > 2 else (gx, gy)
    g3x, g3y = sample_goals[3] if n_goals > 3 else (gx, gy)
    g4x, g4y = sample_goals[4] if n_goals > 4 else (gx, gy)
    g5x, g5y = sample_goals[5] if n_goals > 5 else (gx, gy)

    while open_heap and expansions < max_expansions:
        _, _, cur = heapq.heappop(open_heap)
        if cur in closed:
            continue
        if cur in goal_set:
            return _reconstruct(came_from, start, cur)
        closed.add(cur)
        expansions += 1
        cur_g = g_score[cur]
        nxt_step = hop_depth[cur] + 1
        cur_in_dead = dead_ends is not None and cur in dead_ends
        cx, cy = cur
        cur_out_d = (abs(cx - cx0) + abs(cy - cy0)) if outward_from is not None else 0

        for dx, dy in ORTHO_DIRS:
            nxt = (cx + dx, cy + dy)
            if nxt in closed or nxt in blocked:
                continue
            is_known = nxt in walkable
            if not is_known and not allow_unknown and nxt not in goal_set:
                continue
            if is_known:
                step_cost = unverified_cost if (use_weights and nxt not in verified_safe) else 1.0
            else:
                step_cost = unknown_cost
            if dead_ends and nxt in dead_ends and nxt not in goal_set:
                if not cur_in_dead:
                    step_cost += dead_end_cost
            if danger and nxt in danger:
                step_cost += danger_cost
            if nxt_step <= reserved_end_max_step:
                if reserved_steps and (nxt_step, nxt) in reserved_steps:
                    step_cost += 35.0
                if reserved_edges and (nxt_step, cur, nxt) in reserved_edges:
                    step_cost += 40.0
                if reserved_ends and nxt in reserved_ends and nxt not in goal_set:
                    step_cost += 65.0
            if step_penalties:
                step_cost += step_penalties.get(nxt, 0.0)
            if outward_from is not None and outward_penalty > 0.0:
                nx, ny = nxt
                if (abs(nx - cx0) + abs(ny - cy0)) > cur_out_d:
                    step_cost += outward_penalty
            tentative_g = cur_g + step_cost
            if tentative_g < g_score.get(nxt, float("inf")):
                g_score[nxt] = tentative_g
                hop_depth[nxt] = nxt_step
                came_from[nxt] = cur
                nx, ny = nxt
                hv = abs(nx - gx) + abs(ny - gy)
                if n_goals > 1:
                    h1 = abs(nx - g1x) + abs(ny - g1y)
                    if h1 < hv:
                        hv = h1
                    if n_goals > 2:
                        h2 = abs(nx - g2x) + abs(ny - g2y)
                        if h2 < hv:
                            hv = h2
                        if n_goals > 3:
                            h3 = abs(nx - g3x) + abs(ny - g3y)
                            if h3 < hv:
                                hv = h3
                            if n_goals > 4:
                                h4 = abs(nx - g4x) + abs(ny - g4y)
                                if h4 < hv:
                                    hv = h4
                                if n_goals > 5:
                                    h5 = abs(nx - g5x) + abs(ny - g5y)
                                    if h5 < hv:
                                        hv = h5
                if has_teleports:
                    hv *= max(0.65, heuristic_weight * 0.65)
                elif heuristic_weight != 1.0:
                    hv *= heuristic_weight
                counter += 1
                heapq.heappush(open_heap, (tentative_g + hv, counter, nxt))

        if teleport_links and cur in teleport_links and cur != start:
            dest = teleport_links[cur]
            if dest not in closed and dest not in blocked and (dest in walkable or dest in goal_set):
                tentative_g = cur_g + 1.0
                if tentative_g < g_score.get(dest, float("inf")):
                    g_score[dest] = tentative_g
                    hop_depth[dest] = nxt_step
                    came_from[dest] = cur
                    nx, ny = dest
                    hv = abs(nx - gx) + abs(ny - gy)
                    if has_teleports:
                        hv *= max(0.65, heuristic_weight * 0.65)
                    elif heuristic_weight != 1.0:
                        hv *= heuristic_weight
                    counter += 1
                    heapq.heappush(open_heap, (tentative_g + hv, counter, dest))

    return None


def astar_toward_point(
    start: Coord,
    target: Coord,
    walkable: set[Coord],
    blocked: set[Coord],
    allow_unknown: bool = True,
    unknown_cost: float = 4.5,
    max_expansions: int = 3000,
    visited_counts: Optional[dict[Coord, int]] = None,
    visited_weight: float = 0.4,
    step_penalties: Optional[dict[Coord, float]] = None,
    danger_cells: Optional[set[Coord]] = None,
    danger_cost: float = 250.0,
    verified_safe: Optional[set[Coord]] = None,
    unverified_cost: float = 1.0,
    teleport_links: Optional[dict[Coord, Coord]] = None,
    dead_ends: Optional[set[Coord]] = None,
    dead_end_cost: float = 45.0,
    reserved_steps: Optional[set[tuple[int, Coord]]] = None,
    reserved_ends: Optional[set[Coord]] = None,
    heuristic_weight: float = 1.0,
    reserved_end_max_step: int = 10,
    reserved_edges: Optional[set[tuple[int, Coord, Coord]]] = None,
) -> Optional[list[Coord]]:
    """Find weighted path to `target`, or to closest reachable node to `target`."""
    if start == target:
        return []

    tx, ty = target
    start_h = abs(start[0] - tx) + abs(start[1] - ty)
    open_heap: list[tuple[float, int, Coord]] = [(float(start_h), 0, start)]
    counter = 0
    g_score: dict[Coord, float] = {start: 0.0}
    hop_depth: dict[Coord, int] = {start: 0}
    came_from: dict[Coord, Coord] = {}
    closed: set[Coord] = set()
    best_node = start
    best_h = start_h
    expansions = 0
    danger = danger_cells or ()
    use_weights = verified_safe is not None and unverified_cost > 1.001
    has_teleports = bool(teleport_links)

    while open_heap and expansions < max_expansions:
        _, _, cur = heapq.heappop(open_heap)
        if cur in closed:
            continue
        if cur == target:
            return _reconstruct(came_from, start, cur)
        closed.add(cur)
        expansions += 1

        cx, cy = cur
        cur_h = abs(cx - tx) + abs(cy - ty)
        cur_penalty = step_penalties.get(cur, 0.0) if step_penalties else 0.0
        if (
            cur_h < best_h
            and (not dead_ends or cur not in dead_ends)
            and cur not in danger
            and cur_penalty < 40.0
        ):
            best_h = cur_h
            best_node = cur

        cur_g = g_score[cur]
        nxt_step = hop_depth[cur] + 1
        cur_in_dead = dead_ends is not None and cur in dead_ends

        for dx, dy in ORTHO_DIRS:
            nxt = (cx + dx, cy + dy)
            if nxt in closed or nxt in blocked:
                continue
            is_known = nxt in walkable
            if not is_known and not allow_unknown and nxt != target:
                continue
            if is_known:
                step_cost = unverified_cost if (use_weights and nxt not in verified_safe) else 1.0
            else:
                step_cost = unknown_cost
            if dead_ends and nxt in dead_ends and nxt != target:
                if not cur_in_dead:
                    step_cost += dead_end_cost
            if visited_counts and visited_weight > 0.0:
                v = visited_counts.get(nxt, 0)
                if v > 0:
                    step_cost += min(v, 8) * visited_weight
            if nxt_step <= reserved_end_max_step:
                if reserved_steps and (nxt_step, nxt) in reserved_steps:
                    step_cost += 35.0
                if reserved_edges and (nxt_step, cur, nxt) in reserved_edges:
                    step_cost += 40.0
                if reserved_ends and nxt in reserved_ends and nxt != target:
                    step_cost += 65.0
            if step_penalties:
                step_cost += step_penalties.get(nxt, 0.0)
            if danger and nxt in danger:
                step_cost += danger_cost
            tentative_g = cur_g + step_cost
            if tentative_g < g_score.get(nxt, float("inf")):
                g_score[nxt] = tentative_g
                hop_depth[nxt] = nxt_step
                came_from[nxt] = cur
                nh = (abs(nxt[0] - tx) + abs(nxt[1] - ty)) * (
                    0.75 * heuristic_weight if has_teleports else heuristic_weight
                )
                counter += 1
                heapq.heappush(open_heap, (tentative_g + nh, counter, nxt))

        if teleport_links and cur in teleport_links and cur != start:
            dest = teleport_links[cur]
            if dest not in closed and dest not in blocked and (dest in walkable or dest == target):
                tentative_g = cur_g + 1.0
                if tentative_g < g_score.get(dest, float("inf")):
                    g_score[dest] = tentative_g
                    hop_depth[dest] = nxt_step
                    came_from[dest] = cur
                    nh = (abs(dest[0] - tx) + abs(dest[1] - ty)) * 0.75
                    counter += 1
                    heapq.heappush(open_heap, (tentative_g + nh, counter, dest))

    if best_node != start:
        return _reconstruct(came_from, start, best_node)
    return None


def find_dash_path(
    start: Coord,
    mouse_facing: str,
    target_pos: Coord,
    max_steps_before_target: int,
    walkable: set[Coord],
    blocked: set[Coord],
    y_up_sign: int = -1,
) -> Optional[list[Coord]]:
    """Build a valid dash path ending at `target_pos`."""
    fx, fy = dir_vec(mouse_facing, y_up_sign)
    pre_cell = (target_pos[0] - fx, target_pos[1] - fy)

    if pre_cell in blocked or pre_cell == target_pos:
        return None
    if pre_cell not in walkable and pre_cell != start:
        return None
    if start == pre_cell:
        return [target_pos]
    if manhattan(start, pre_cell) > max_steps_before_target:
        return None

    queue: deque[Coord] = deque([start])
    came_from: dict[Coord, Coord] = {}
    dist: dict[Coord, int] = {start: 0}

    while queue:
        cur = queue.popleft()
        cur_d = dist[cur]
        if cur_d >= max_steps_before_target:
            continue
        cx, cy = cur
        for dx, dy in ORTHO_DIRS:
            nxt = (cx + dx, cy + dy)
            if nxt in dist or nxt in blocked or nxt == target_pos:
                continue
            if nxt not in walkable:
                continue
            dist[nxt] = cur_d + 1
            came_from[nxt] = cur
            if nxt == pre_cell:
                route = _reconstruct(came_from, start, pre_cell)
                route.append(target_pos)
                return route
            queue.append(nxt)

    return None


def _reconstruct(came_from: dict[Coord, Coord], start: Coord, end: Coord) -> list[Coord]:
    raw: list[Coord] = []
    cur = end
    while cur != start:
        raw.append(cur)
        cur = came_from[cur]
    raw.reverse()
    out: list[Coord] = []
    prev = start
    for cell in raw:
        if abs(cell[0] - prev[0]) + abs(cell[1] - prev[1]) != 1:
            break
        out.append(cell)
        prev = cell
    return out