"""Deterministic offline navigation benchmark. Run python tests/maze_sim.py.

An 823-wide slice with two-cell corridors, partial sight, collisions, hidden
hatches, coins and cheese. No opponents, balls, gear or teleports. This compares
one expedition, not expected tournament scores.
"""

from __future__ import annotations

import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.delivery import DeliveryStrategy
from src.models import Mouse, PlayerResponse
from src.strategy import BotStrategy
from src.world import dir_vec, manhattan, to_coord, vec_to_facing


def maze(seed):
    rng = random.Random(seed)
    nodes = {(x, y) for x in range(23, 412, 4) for y in range(371, 452, 4)}
    floor = {(x, y) for x in range(18, 24) for y in range(410, 413)}
    floor.update((x, y) for x in range(23, 28) for y in range(371, 453))
    # Randomized spanning tree plus extra connections between corridors.
    edges = []
    roots = {p: p for p in nodes}

    def root(p):
        while p != roots[p]:
            p = roots[p]
        return p

    for x, y in sorted(nodes):
        for q in ((x + 4, y), (x, y + 4)):
            if q in nodes:
                edges.append(((x, y), q))
    rng.shuffle(edges)
    for p, q in edges:
        a, b = root(p), root(q)
        if a == b and rng.random() > 0.24:
            continue
        roots[a] = b
        floor.update((x, y) for x in range(p[0], q[0] + 2) for y in range(p[1], q[1] + 2))
    choices = sorted(p for p in floor if 45 < p[0] < 405)
    rng.shuffle(choices)
    return floor, dict.fromkeys(choices[: len(choices) // 100], 0), set(choices[-65:]), set(choices[-125:-65])


def vision(mice, floor):
    # Approximate the forward half-plane using short rays stopped by walls.
    seen = set()
    for m in mice:
        x, y = m.pos
        fx, fy = dir_vec(m.facing)
        for i in range(-10, 11):
            for u, v in ((10, i), (abs(i), -10), (abs(i), 10)):
                for j in range(1, 11):
                    p = x + round((fx * u - fy * v) * j / 10), y + round((fy * u + fx * v) * j / 10)
                    seen.add(p)
                    if p not in floor:
                        break
        seen.add(m.pos)
    return seen


def simulate(bot, seed, limit=400, trace=False, sparse=False):
    floor, traps, coins, cheese = maze(seed)
    if sparse:
        coins.clear()
        cheese.clear()
    exits = {(411, 411), (411, 412)}
    mice = [Mouse(id=str(i), position=[18 + i % 3, 410 + i // 3]) for i in range(7)]
    results = []
    evacs = delivered = hits = elapsed = 0
    for turn in range(limit):
        if not mice:
            break
        seen = vision(mice, floor)
        state = PlayerResponse.model_validate(
            {
                "roundId": str(seed),
                "turnNo": turn,
                "nextTurnIn": 1.45,
                "size": [823, 823],
                "mice": mice,
                "cells": list(seen & floor),
                "walls": list(seen - floor),
                "coins": list(seen & coins),
                "cheese": list(seen & cheese),
                "evacuationCells": list(seen & exits),
                "moves": results,
            }
        )
        cmd = bot.decide(state)
        if cmd.recall:
            break
        elapsed += 1
        actions = {c.id: c for c in cmd.mice}
        if trace and turn % 10 == 0:
            print(turn, [m.pos for m in mice], hits, evacs)
        reasons, paths = {}, {}
        for m in mice:
            action = actions[m.id]
            if action.heal:
                m.pocket.cheese -= action.heal
                m.hp = min(100, m.hp + 50 * action.heal)
            path = paths[m.id] = [m.pos]
            assert len(action.path or []) <= m.speed
            for q in map(to_coord, action.path or []):
                assert manhattan(path[-1], q) == 1
                if q not in floor:
                    reasons[m.id] = "wall"
                    break
                if path[-1][0] >= 23 and q[0] < 23:
                    reasons[m.id] = "spawn"
                    break
                path.append(q)
                if traps.get(q, limit) <= turn:
                    break
        while True:
            groups = defaultdict(list)
            for mid, path in paths.items():
                groups[path[-1]].append(mid)
            if len(groups) == len(paths):
                break
            for group in groups.values():
                if len(group) <= 1:
                    continue
                least = min(len(paths[i]) for i in group)
                tied = sum(len(paths[i]) == least for i in group) > 1
                for mid in group:
                    if tied or len(paths[mid]) > least:
                        paths[mid].pop()
                        reasons[mid] = "collision"
        results = []
        for m in mice.copy():
            c = actions[m.id]
            path = paths[m.id]
            if len(path) > 1:
                m.position = list(path[-1])
                m.facing = vec_to_facing(m.pos[0] - path[-2][0], m.pos[1] - path[-2][1])
            if path[0][0] < 23 <= m.pos[0]:
                m.immunityTurns = 8
            else:
                m.immunityTurns = max(0, m.immunityTurns - 1)
            if turn >= 10 and path[0][0] < 23:
                m.hp -= 10
            if traps.get(m.pos, limit) <= turn:
                m.hp -= 50
                hits += 1
                traps[m.pos] = turn + 6
                reasons[m.id] = "trap"
            results.append(
                {
                    "mouseId": m.id,
                    "position": m.position,
                    "facing": m.facing,
                    "action": "heal" if c.heal else "move",
                    "steps": len(path) - 1,
                    "requested": len(c.path or []),
                    "completed": m.id not in reasons,
                    "alive": m.hp > 0,
                    "reason": reasons.get(m.id, ""),
                }
            )
            if m.hp <= 0:
                mice.remove(m)
                continue
            if m.pos in coins and m.pocket.coins < 5:
                coins.remove(m.pos)
                m.pocket.coins += 1
            if m.pos in cheese and m.pocket.cheese < 2:
                cheese.remove(m.pos)
                m.pocket.cheese += 1
            if m.pos in exits:
                mice.remove(m)
                delivered += m.pocket.coins
                evacs += 1
    return {"evacuated": evacs, "coins": delivered, "hatches": hits, "remaining": len(mice), "turns": elapsed}


if __name__ == "__main__":
    for seed in range(3):
        for strategy in (DeliveryStrategy, BotStrategy):
            print(seed, strategy.__name__, simulate(strategy(), seed), flush=True)
