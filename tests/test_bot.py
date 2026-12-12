"""Unit tests for DatsEscape bot components, pathfinding, memory, and strategy."""

from __future__ import annotations

import math
import sys
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.client import GameApiClient, SlidingWindowRateLimiter
from src.config import Settings
from src.models import CommandMouse, MousePocket, PlayerResponse
from src.pathfinding import find_dash_path
from src.runner import BotRunner
from src.strategy import BotStrategy, plan_legal_dash
from src.world import WorldMemory, dir_vec


class TestModelsAndRateLimiter(unittest.TestCase):
    def test_omitted_lists_default_to_empty(self) -> None:
        raw = {
            "roundId": "r-1",
            "turnNo": 5,
            "nextTurnIn": 1.1,
            "mice": [{"id": "m1", "position": [10, 7], "speed": 5}],
        }
        resp = PlayerResponse.model_validate(raw)
        self.assertEqual(resp.enemy, [])
        self.assertEqual(resp.moves, [])
        self.assertEqual(resp.trapEvents, [])
        self.assertEqual(resp.bags, [])
        self.assertEqual(resp.mice[0].pos, (10, 7))

    def test_rate_limiter_enforces_max_3_per_window(self) -> None:
        limiter = SlidingWindowRateLimiter(max_requests=3, window_sec=0.25)
        t0 = time.monotonic()
        for _ in range(4):
            limiter.acquire()
        elapsed = time.monotonic() - t0
        self.assertGreaterEqual(elapsed, 0.22)


class TestWorldMemory(unittest.TestCase):
    def test_tracked_ball_deduplicates_and_predicts_return_bounce_unseen(self) -> None:
        world = WorldMemory()
        cells = [[64, y] for y in range(370, 397)]
        walls = [[64, 369], [64, 397]]
        s1 = PlayerResponse.model_validate(
            {
                "roundId": "r-ball-track",
                "turnNo": 66,
                "cells": cells,
                "walls": walls,
                "mice": [{"id": "m1", "position": [63, 392]}],
                "traps": [{"type": "ball", "position": [64, 388], "facing": "down", "active": True}],
            }
        )
        world.update(s1)
        # Advance 5 turns out of sight: 388->394->bounce@397->392->386->380->374 (up)
        for t in range(67, 72):
            s_unseen = PlayerResponse.model_validate(
                {
                    "roundId": "r-ball-track",
                    "turnNo": t,
                    "cells": [[60, 372]],
                    "mice": [{"id": "m1", "position": [60, 372]}],
                }
            )
            world.update(s_unseen)
        self.assertEqual(len(world.tracked_balls), 1)
        self.assertIn((64, 372), world.ball_danger_cells)

    def test_wall_shadow_detects_multi_cell_corridor_wall(self) -> None:
        world = WorldMemory()
        s = PlayerResponse.model_validate(
            {
                "roundId": "r-shadow",
                "turnNo": 1,
                "cells": [[x, 403] for x in range(38, 50)],
                "walls": [[38, 402]],
                "mice": [{"id": "m1", "position": [38, 403]}],
            }
        )
        world.update(s)
        self.assertTrue(world.frontier_is_wall_shadow((42, 403), (42, 402)))
        self.assertFalse(world.frontier_is_wall_shadow((49, 403), (50, 403)))

    def test_trap_stays_blocked_for_entire_round(self) -> None:
        world = WorldMemory()
        state_n = PlayerResponse.model_validate(
            {
                "roundId": "r-trap",
                "turnNo": 10,
                "cells": [[10, 10], [11, 10], [12, 10]],
                "mice": [{"id": "m1", "position": [10, 10]}],
                "trapEvents": [{"mouseId": "m1", "position": [11, 10], "type": "hatch"}],
            }
        )
        world.update(state_n)
        # Once discovered, trap remains blocked until round end (turns 11, 15, 17, 200).
        self.assertTrue(world.is_trap_dangerous((11, 10), next_turn=11, has_cap=False))
        self.assertTrue(world.is_trap_dangerous((11, 10), next_turn=15, has_cap=False))
        self.assertTrue(world.is_trap_dangerous((11, 10), next_turn=200, has_cap=True))
        self.assertIn((11, 10), world.known_traps)
        self.assertIn((11, 10), world.blocked_for_mouse(state_n.mice[0], next_turn=12, include_traps=True))

    def test_ball_prediction_and_wall_bounce(self) -> None:
        world = WorldMemory()
        state = PlayerResponse.model_validate(
            {
                "roundId": "r-ball",
                "turnNo": 1,
                "cells": [[10, 10], [11, 10], [12, 10]],
                "walls": [[13, 10]],
                "mice": [{"id": "m1", "position": [9, 10]}],
                "traps": [{"type": "ball", "position": [10, 10], "facing": "right", "active": True}],
            }
        )
        world.update(state)
        # Ball at (10,10) moving right 6 steps hits wall at (13,10): 10->11->12->bounce->11->10->9->8
        self.assertIn((11, 10), world.ball_danger_cells)
        self.assertIn((12, 10), world.ball_danger_cells)
        self.assertIn((8, 10), world.ball_danger_cells)
        self.assertNotIn((13, 10), world.ball_danger_cells)

    def test_ball_strike_cell_remembered_as_hotspot(self) -> None:
        world = WorldMemory()
        s = PlayerResponse.model_validate(
            {
                "roundId": "r-hotspot",
                "turnNo": 10,
                "cells": [[431, 24], [432, 24], [433, 24]],
                "mice": [{"id": "m2", "position": [431, 24]}],
                "trapEvents": [{"mouseId": "m1", "position": [432, 24], "type": "ball"}],
            }
        )
        world.update(s)
        blocked = world.blocked_for_mouse(s.mice[0], next_turn=11, include_balls=True)
        self.assertIn((432, 24), blocked)

    def test_disarmed_ball_still_marked_dangerous(self) -> None:
        world = WorldMemory()
        state = PlayerResponse.model_validate(
            {
                "roundId": "r-ball-off",
                "turnNo": 1,
                "cells": [[10, 10], [11, 10], [12, 10]],
                "mice": [{"id": "m1", "position": [9, 10]}],
                "traps": [{"type": "ball", "position": [10, 10], "facing": "right", "active": False}],
            }
        )
        world.update(state)
        self.assertIn((11, 10), world.ball_danger_cells)

    def test_round_change_resets_memory(self) -> None:
        world = WorldMemory()
        s1 = PlayerResponse.model_validate(
            {
                "roundId": "round-A",
                "turnNo": 1,
                "cells": [[1, 1]],
                "coins": [[1, 1, 2]],
                "mice": [{"id": "m1", "position": [1, 1]}],
            }
        )
        world.update(s1)
        self.assertIn((1, 1), world.coins)
        s2 = PlayerResponse.model_validate(
            {
                "roundId": "round-B",
                "turnNo": 0,
                "cells": [[20, 20]],
                "mice": [{"id": "m1", "position": [20, 20]}],
            }
        )
        world.update(s2)
        self.assertEqual(world.round_id, "round-B")
        self.assertNotIn((1, 1), world.coins)

    def test_hatch_and_teleport_learned_from_moves_when_trap_events_empty(self) -> None:
        world = WorldMemory()
        s0 = PlayerResponse.model_validate(
            {
                "roundId": "r-learn-traps",
                "turnNo": 10,
                "size": [823, 823],
                "cells": [[10, 10], [11, 10], [12, 10], [10, 11], [11, 11], [12, 12]],
                "mice": [
                    {"id": "m1", "position": [10, 10]},
                    {"id": "m2", "position": [10, 11]},
                ],
            }
        )
        world.update(s0)
        world.record_sent_commands({"m1": [(11, 10), (12, 10)], "m2": [(11, 11)]})
        s1 = PlayerResponse.model_validate(
            {
                "roundId": "r-learn-traps",
                "turnNo": 11,
                "size": [823, 823],
                "cells": [[10, 10], [11, 10], [12, 10], [10, 11], [11, 11], [12, 12]],
                "mice": [
                    {"id": "m1", "position": [11, 10], "hp": 50},
                    {"id": "m2", "position": [12, 12], "hp": 100},
                ],
                "trapEvents": [],
                "moves": [
                    {"mouseId": "m1", "action": "move", "steps": 1, "completed": False, "reason": "trap", "position": [11, 10]},
                    {"mouseId": "m2", "action": "move", "steps": 1, "completed": False, "reason": "teleport", "position": [12, 12]},
                ],
            }
        )
        world.update(s1)
        self.assertTrue(world.is_trap_dangerous((11, 10), next_turn=17, has_cap=False))
        # Teleport (11, 11) -> (12, 12) saves only 2 cells toward (411, 411) (< 15), so blocked permanently.
        self.assertTrue(world.is_trap_dangerous((11, 11), next_turn=17, has_cap=False))


class TestPathfindingAndDash(unittest.TestCase):
    def test_dash_path_stops_at_pre_cell_matching_facing(self) -> None:
        walkable = {(x, 0) for x in range(0, 10)}
        path = find_dash_path(
            start=(0, 0),
            mouse_facing="right",
            target_pos=(9, 0),
            max_steps_before_target=8,
            walkable=walkable,
            blocked=set(),
        )
        self.assertIsNotNone(path)
        assert path is not None
        self.assertEqual(path[-1], (9, 0))
        self.assertEqual(path[-2], (8, 0))
        self.assertEqual(len(path) - 1, 8)

    def test_dash_path_fails_if_facing_wrong_and_pre_cell_blocked(self) -> None:
        walkable = {(x, 0) for x in range(0, 10)}
        # Target at (9,0); mouse facing left -> pre_cell is (10,0) which is not walkable.
        path = find_dash_path(
            start=(0, 0),
            mouse_facing="left",
            target_pos=(9, 0),
            max_steps_before_target=8,
            walkable=walkable,
            blocked=set(),
        )
        self.assertIsNone(path)


class TestBotStrategy(unittest.TestCase):
    def test_stops_on_cheese_cell_on_ring_instead_of_chasing_coins(self) -> None:
        strategy = BotStrategy(explicit_center=(411, 411))
        cells = [[x, 804] for x in range(405, 420)]
        state = PlayerResponse.model_validate(
            {
                "roundId": "r-cheese-ring",
                "turnNo": 2,
                "size": [823, 823],
                "cells": cells,
                "coins": [[407, 804, 1]],
                "cheese": [[408, 804, 1]],
                "mice": [{"id": "m1", "position": [405, 804], "facing": "right", "speed": 5, "hp": 80}],
            }
        )
        cmd = strategy.decide(state)
        self.assertEqual(len(cmd.mice), 1)
        path = cmd.mice[0].path
        self.assertIsNotNone(path)
        assert path is not None
        self.assertEqual(path[-1], [408, 804])

    def test_two_mice_do_not_collide_on_same_end_cell(self) -> None:
        strategy = BotStrategy()
        cells = [[x, 10] for x in range(10, 18)] + [[11, 11], [12, 11]]
        state = PlayerResponse.model_validate(
            {
                "roundId": "r-coop",
                "turnNo": 2,
                "cells": cells,
                "coins": [[12, 10, 3]],
                "mice": [
                    {"id": "m1", "position": [10, 10], "facing": "right", "speed": 5},
                    {"id": "m2", "position": [10, 11], "facing": "right", "speed": 5},
                ],
            }
        )
        cmd = strategy.decide(state)
        end_cells = []
        for m in cmd.mice:
            if m.path:
                end_cells.append(tuple(m.path[-1]))
        self.assertEqual(len(end_cells), len(set(end_cells)))

    def test_heal_when_low_hp_and_safe(self) -> None:
        strategy = BotStrategy()
        state = PlayerResponse.model_validate(
            {
                "roundId": "r-heal",
                "turnNo": 3,
                "cells": [[10, 10], [11, 10]],
                "mice": [
                    {
                        "id": "m1",
                        "position": [10, 10],
                        "hp": 40,
                        "pocket": {"cheese": 2, "coins": 1},
                    }
                ],
            }
        )
        cmd = strategy.decide(state)
        self.assertEqual(cmd.mice[0].heal, 1)
        self.assertIsNone(cmd.mice[0].path)

    def test_extracts_map_size_center_without_center_evacuation(self) -> None:
        strategy = BotStrategy()
        cells = [[x, 18] for x in range(405, 420)]
        state = PlayerResponse.model_validate(
            {
                "roundId": "r-api-size",
                "turnNo": 5,
                "size": [823, 823],
                "cells": cells,
                "evacCells": [[411, 411], [412, 411]],
                "mice": [{"id": "m1", "position": [411, 18], "facing": "right", "speed": 5}],
            }
        )
        cmd = strategy.decide(state)
        self.assertEqual(strategy.world.estimated_center, (411, 411))
        self.assertTrue(cmd.mice[0].path)

    def test_evacuate_breaks_out_of_dead_end_corner_without_ping_pong(self) -> None:
        strategy = BotStrategy(explicit_center=(450, 450))
        # U-shaped dead end at (172, 691) closest to (450, 450); open corridor goes left then down/up.
        cells = [[170, 691], [171, 691], [172, 691], [170, 692], [170, 693], [169, 693]]
        walls = [[173, 691], [172, 690], [172, 692], [171, 690], [171, 692]]
        # Run 8 turns; mouse should exit toward the open corridor instead of bouncing 171<->172 forever.
        pos = [172, 691]
        seen = []
        for t in range(1, 9):
            state = PlayerResponse.model_validate(
                {
                    "roundId": "r-deadend",
                    "turnNo": t,
                    "cells": cells,
                    "walls": walls,
                    "mice": [{"id": "m1", "position": pos, "speed": 5, "pocket": {"coins": 4}}],
                }
            )
            cmd = strategy.decide(state)
            if cmd.mice[0].path:
                pos = cmd.mice[0].path[-1]
            seen.append(tuple(pos))
        # Must reach beyond [171, 691] / [172, 691] into the escape corridor.
        self.assertTrue(any(p not in ((171, 691), (172, 691)) for p in seen))

    def test_evacuate_at_4_coins_anywhere(self) -> None:
        strategy = BotStrategy(explicit_center=(450, 450))
        cells = [[x, 450] for x in range(50, 70)]
        state = PlayerResponse.model_validate(
            {
                "roundId": "r-evac-4",
                "turnNo": 20,
                "cells": cells,
                "mice": [
                    {
                        "id": "m1",
                        "position": [50, 450],
                        "facing": "right",
                        "speed": 5,
                        "pocket": {"coins": 4, "cheese": 1},
                    }
                ],
            }
        )
        cmd = strategy.decide(state)
        path = cmd.mice[0].path
        self.assertIsNotNone(path)
        assert path is not None
        self.assertEqual(path[-1], [55, 450])

    def test_evacuate_at_5_coins_even_with_belt(self) -> None:
        strategy = BotStrategy(explicit_center=(450, 450))
        cells = [[x, 450] for x in range(100, 120)]
        state = PlayerResponse.model_validate(
            {
                "roundId": "r-evac-belt",
                "turnNo": 20,
                "cells": cells,
                "mice": [
                    {
                        "id": "m1",
                        "position": [100, 450],
                        "facing": "right",
                        "speed": 5,
                        "pocket": {"coins": 5, "cheese": 1},
                        "equipment": {"belt": 1},
                    }
                ],
            }
        )
        cmd = strategy.decide(state)
        path = cmd.mice[0].path
        self.assertIsNotNone(path)
        assert path is not None
        self.assertEqual(path[-1], [105, 450])

    def test_evacuate_toward_explicit_center_when_full_coins(self) -> None:
        strategy = BotStrategy(explicit_center=(50, 50))
        cells = [[x, 50] for x in range(10, 51)]
        state = PlayerResponse.model_validate(
            {
                "roundId": "r-evac",
                "turnNo": 20,
                "cells": cells,
                "mice": [
                    {
                        "id": "m1",
                        "position": [10, 50],
                        "facing": "right",
                        "speed": 5,
                        "pocket": {"coins": 5, "cheese": 0},
                    }
                ],
            }
        )
        cmd = strategy.decide(state)
        path = cmd.mice[0].path
        self.assertIsNotNone(path)
        assert path is not None
        self.assertEqual(path[-1], [15, 50])

    def test_frontier_step_when_already_standing_on_frontier(self) -> None:
        strategy = BotStrategy()
        # Mouse at (10, 10), only (10, 10) is known walkable; neighbors are unknown.
        state = PlayerResponse.model_validate(
            {
                "roundId": "r-frontier",
                "turnNo": 1,
                "cells": [[10, 10]],
                "mice": [{"id": "m1", "position": [10, 10], "speed": 5}],
            }
        )
        cmd = strategy.decide(state)
        self.assertIsNotNone(cmd.mice[0].path)
        self.assertEqual(len(cmd.mice[0].path or []), 1)

    def test_moving_mouse_does_not_collide_into_healing_ally(self) -> None:
        strategy = BotStrategy()
        # m1 is low HP with cheese -> stays at (11,10) to heal; m2 at (10,10) wants coin at (11,10)
        # m2 must NOT target (11,10) since m1 is staying there!
        state = PlayerResponse.model_validate(
            {
                "roundId": "r-heal-block",
                "turnNo": 2,
                "cells": [[10, 10], [11, 10], [10, 11]],
                "coins": [[11, 10, 1]],
                "mice": [
                    {
                        "id": "m1",
                        "position": [11, 10],
                        "hp": 40,
                        "pocket": {"cheese": 1, "coins": 0},
                    },
                    {
                        "id": "m2",
                        "position": [10, 10],
                        "hp": 100,
                        "speed": 5,
                        "pocket": {"cheese": 0, "coins": 0},
                    },
                ],
            }
        )
        cmd = strategy.decide(state)
        m1_cmd = next(m for m in cmd.mice if m.id == "m1")
        m2_cmd = next(m for m in cmd.mice if m.id == "m2")
        self.assertEqual(m1_cmd.heal, 1)
        if m2_cmd.path:
            self.assertNotEqual(m2_cmd.path[-1], [11, 10])

    def test_ring_cheese_pickup_when_hurt(self) -> None:
        strategy = BotStrategy(explicit_center=(411, 411))
        cells = [[x, 804] for x in range(405, 420)]
        state = PlayerResponse.model_validate(
            {
                "roundId": "r-cheese-wolf",
                "turnNo": 20,
                "size": [823, 823],
                "cells": cells,
                "cheese": [[408, 804]],
                "mice": [
                    {
                        "id": "m1",
                        "position": [405, 804],
                        "facing": "right",
                        "hp": 70,
                        "speed": 5,
                        "pocket": {"coins": 0, "cheese": 0},
                    }
                ],
            }
        )
        cmd = strategy.decide(state)
        self.assertEqual(cmd.mice[0].path[-1], [408, 804])

    def test_hatch_detected_from_silent_50_hp_drop(self) -> None:
        world = WorldMemory()
        s0 = PlayerResponse.model_validate(
            {
                "roundId": "r-silent-hatch",
                "turnNo": 10,
                "cells": [[60, 414], [63, 414]],
                "mice": [{"id": "m1", "position": [60, 414], "hp": 75}],
            }
        )
        world.update(s0)
        s1 = PlayerResponse.model_validate(
            {
                "roundId": "r-silent-hatch",
                "turnNo": 11,
                "cells": [[60, 414], [63, 414]],
                "mice": [{"id": "m1", "position": [63, 414], "hp": 25}],
                "moves": [{"mouseId": "m1", "action": "move", "steps": 3, "completed": True, "position": [63, 414]}],
            }
        )
        world.update(s1)
        self.assertTrue(world.is_trap_dangerous((63, 414), next_turn=17))

    def test_never_emits_stationary_turn_when_safe_neighbor_exists(self) -> None:
        strategy = BotStrategy()
        cells = [[x, 10] for x in range(10, 20)] + [[16, 11], [16, 12]]
        # Non-immediate threat (e1 on cd=1) with safe passable cells -> must move, not turn!
        s_active = PlayerResponse.model_validate(
            {
                "roundId": "r-no-turn",
                "turnNo": 5,
                "cells": cells,
                "mice": [
                    {
                        "id": "m1",
                        "position": [16, 10],
                        "facing": "right",
                        "hp": 50,
                        "pocket": {"coins": 3, "cheese": 0},
                    }
                ],
                "enemy": [
                    {
                        "id": "e1",
                        "position": [11, 10],
                        "facing": "right",
                        "dashCooldown": 1,
                        "walked": [[10, 10], [11, 10]],
                    }
                ],
            }
        )
        cmd = strategy.decide(s_active)
        self.assertIsNone(cmd.mice[0].facing)
        self.assertIsNotNone(cmd.mice[0].path)
        assert cmd.mice[0].path is not None
        self.assertGreaterEqual(len(cmd.mice[0].path), 1)

        # However when e1 (dashCooldown=0) delivers lethal 50-HP Phase-4 backstab, even cd==0 mouse MUST turn in Phase 3 to survive!
        strategy_lethal = BotStrategy()
        s_lethal = PlayerResponse.model_validate(
            {
                "roundId": "r-p3-save-cd0",
                "turnNo": 5,
                "cells": cells,
                "mice": [
                    {
                        "id": "m1",
                        "position": [16, 10],
                        "facing": "right",
                        "hp": 50,
                        "dashCooldown": 0,
                        "pocket": {"coins": 3, "cheese": 0},
                    }
                ],
                "enemy": [
                    {
                        "id": "e1",
                        "position": [11, 10],
                        "facing": "right",
                        "dashCooldown": 0,
                        "walked": [[10, 10], [11, 10]],
                    }
                ],
            }
        )
        cmd_l = strategy_lethal.decide(s_lethal)
        self.assertEqual(cmd_l.mice[0].facing, "left")

        # When completely boxed in on all 4 sides (3 walls + 1 enemy), wait/turn is allowed.
        strategy2 = BotStrategy()
        s_boxed = PlayerResponse.model_validate(
            {
                "roundId": "r-boxed",
                "turnNo": 5,
                "cells": [[10, 10], [11, 10]],
                "walls": [[9, 10], [10, 9], [10, 11]],
                "mice": [{"id": "m1", "position": [10, 10], "facing": "up"}],
                "enemy": [{"id": "e1", "position": [11, 10], "facing": "left"}],
            }
        )
        cmd2 = strategy2.decide(s_boxed)
        self.assertIsNone(cmd2.mice[0].path)

    def test_corridor_prefers_sprint_over_wall_shadow_side_poke(self) -> None:
        strategy = BotStrategy()
        # Open horizontal corridor [60..70, 491] with wall at [61, 490]; [62, 490] is hidden behind [61, 490].
        cells = [[x, 491] for x in range(60, 71)]
        walls = [[61, 490]]
        state = PlayerResponse.model_validate(
            {
                "roundId": "r-corridor",
                "turnNo": 10,
                "cells": cells,
                "walls": walls,
                "mice": [{"id": "m1", "position": [60, 491], "facing": "right", "speed": 7}],
            }
        )
        cmd = strategy.decide(state)
        path = cmd.mice[0].path
        self.assertIsNotNone(path)
        assert path is not None
        # Should sprint down the corridor instead of poking sideways into [62, 490] after 2 steps.
        self.assertGreaterEqual(len(path), 5)
        self.assertNotIn([62, 490], path)

    def test_cheese_boost_avoided_when_hurt_for_low_cheese(self) -> None:
        strategy = BotStrategy()
        cells = [[x, 10] for x in range(10, 21)]
        state = PlayerResponse.model_validate(
            {
                "roundId": "r-no-boost",
                "turnNo": 5,
                "cells": cells,
                "mice": [
                    {
                        "id": "m1",
                        "position": [10, 10],
                        "facing": "right",
                        "hp": 50,
                        "pocket": {"cheese": 1, "coins": 0},
                    }
                ],
                "enemy": [
                    {
                        "id": "e1",
                        "position": [20, 10],
                        "facing": "right",
                        "hp": 50,
                        "dashCooldown": 1,
                        "immunityTurns": 0,
                        "seenBy": ["m1"],
                    }
                ],
            }
        )
        cmd = strategy.decide(state)
        self.assertIsNone(cmd.mice[0].boost)

    def test_does_not_end_movement_on_stationary_enemy_cell(self) -> None:
        strategy = BotStrategy(explicit_center=(450, 450))
        cells = [[70, 423], [71, 423], [72, 423], [73, 423], [74, 423], [72, 424]]
        state = PlayerResponse.model_validate(
            {
                "roundId": "r-enemy-block",
                "turnNo": 5,
                "cells": cells,
                "mice": [{"id": "m1", "position": [72, 423], "facing": "right", "speed": 1}],
                "enemy": [{"id": "e1", "position": [73, 423], "hp": 80}],
            }
        )
        cmd = strategy.decide(state)
        if cmd.mice[0].path:
            self.assertNotEqual(cmd.mice[0].path[-1], [73, 423])

    def test_does_not_dash_non_lethal_enemy_with_ready_counter_dash(self) -> None:
        strategy = BotStrategy()
        cells = [[x, 10] for x in range(10, 18)]
        state = PlayerResponse.model_validate(
            {
                "roundId": "r-dash-safe",
                "turnNo": 5,
                "cells": cells,
                "mice": [{"id": "m1", "position": [10, 10], "facing": "right", "hp": 100, "dashCooldown": 0}],
                "enemy": [
                    {
                        "id": "e1",
                        "position": [15, 10],
                        "facing": "left",
                        "hp": 100,
                        "dashCooldown": 0,
                        "immunityTurns": 0,
                        "seenBy": ["m1"],
                        "pocket": {"coins": 2, "cheese": 0},
                    }
                ],
            }
        )
        cmd = strategy.decide(state)
        self.assertIsNone(cmd.mice[0].target)

    def test_mystery_all_zero_bag_is_targeted_and_stopped_on(self) -> None:
        strategy = BotStrategy()
        state = PlayerResponse.model_validate(
            {
                "roundId": "r-bag",
                "turnNo": 5,
                "cells": [[10, 10], [11, 10], [12, 10], [13, 10]],
                "bags": [{"position": [12, 10], "coins": 0, "cheese": 0, "armor": 0, "belt": 0, "boots": 0, "cap": 0}],
                "mice": [{"id": "m1", "position": [10, 10], "facing": "right", "speed": 5}],
            }
        )
        cmd = strategy.decide(state)
        self.assertEqual(cmd.mice[0].path[-1], [12, 10])

    def test_two_element_coins_and_cheese_are_collected(self) -> None:
        strategy = BotStrategy()
        state = PlayerResponse.model_validate(
            {
                "roundId": "r-2elem",
                "turnNo": 2,
                "cells": [[10, 10], [11, 10], [12, 10], [13, 10]],
                "coins": [[12, 10]],
                "cheese": [[13, 10]],
                "mice": [{"id": "m1", "position": [10, 10], "facing": "right", "speed": 5}],
            }
        )
        cmd = strategy.decide(state)
        self.assertIn((12, 10), strategy.world.coins)
        self.assertIn((13, 10), strategy.world.cheese)
        self.assertEqual(cmd.mice[0].path[-1], [13, 10])

    def test_y_up_sign_inferred_from_single_step_move(self) -> None:
        world = WorldMemory()
        s0 = PlayerResponse.model_validate(
            {
                "roundId": "r-sign",
                "turnNo": 0,
                "cells": [[10, 10], [10, 11]],
                "mice": [{"id": "m1", "position": [10, 10], "facing": "right"}],
            }
        )
        world.update(s0)
        world.record_sent_commands({"m1": [(10, 11)]})
        s1 = PlayerResponse.model_validate(
            {
                "roundId": "r-sign",
                "turnNo": 1,
                "cells": [[10, 11]],
                "mice": [{"id": "m1", "position": [10, 11], "facing": "up"}],
                "moves": [
                    {
                        "mouseId": "m1",
                        "action": "move",
                        "completed": True,
                        "facing": "up",
                        "position": [10, 11],
                        "steps": 1,
                    }
                ],
            }
        )
        world.update(s1)
        self.assertTrue(world.y_sign_locked)
        self.assertEqual(world.y_up_sign, 1)


class TestRefactoredBehaviorAndBenchmark(unittest.TestCase):
    def test_spawn_rejection_blocks_cell_and_excludes_from_frontiers(self) -> None:
        strategy = BotStrategy(explicit_center=(411, 411))
        # Enemy spawn pocket cells arrive in arena.cells; mouse steps toward (50, 26) -> rejected with spawn.
        s0 = PlayerResponse.model_validate(
            {
                "roundId": "r-spawn",
                "turnNo": 1,
                "size": [823, 823],
                "cells": [[48, 25], [49, 25], [50, 25], [51, 25], [49, 26]],
                "mice": [{"id": "m1", "position": [48, 25], "facing": "right", "speed": 5}],
            }
        )
        strategy.decide(s0)
        strategy.world.record_sent_commands({"m1": [(49, 25), (50, 25), (51, 25)]}, turn_no=1)

        s1 = PlayerResponse.model_validate(
            {
                "roundId": "r-spawn",
                "turnNo": 2,
                "size": [823, 823],
                "cells": [[48, 25], [49, 25], [50, 25], [51, 25], [49, 26]],
                "mice": [{"id": "m1", "position": [49, 25], "facing": "right", "speed": 5}],
                "moves": [
                    {
                        "mouseId": "m1",
                        "action": "move",
                        "steps": 1,
                        "completed": False,
                        "reason": "spawn",
                        "position": [49, 25],
                    }
                ],
            }
        )
        cmd = strategy.decide(s1)
        self.assertIn((50, 25), strategy.world.blocked_spawn_cells)
        self.assertNotIn((50, 25), strategy.world.walkable_cells)
        self.assertNotIn((50, 25), strategy.world.open_frontier_cells)
        self.assertNotIn((50, 25), strategy.world.raw_frontier_cells)
        if cmd.mice[0].path:
            self.assertNotIn([50, 25], cmd.mice[0].path)

    def test_teleport_and_hatch_avoided_by_allies_all_round(self) -> None:
        strategy = BotStrategy(explicit_center=(411, 411))
        corridor = [[x, 30] for x in range(10, 25)] + [[12, 29], [13, 29], [14, 29], [14, 30]]
        s0 = PlayerResponse.model_validate(
            {
                "roundId": "r-tp-allies",
                "turnNo": 10,
                "cells": corridor,
                "mice": [
                    {"id": "m1", "position": [10, 30], "speed": 5},
                    {"id": "m2", "position": [11, 30], "speed": 5},
                ],
            }
        )
        strategy.world.update(s0)
        strategy.world.record_sent_commands(
            {"m1": [(11, 30), (12, 30), (13, 30), (14, 30)], "m2": [(12, 30)]},
            turn_no=10,
        )
        # Turn 11 outcomes with harmful/short teleport (13, 30) -> (13, 35) (saves only 5 toward (411,411) < 15)
        s1 = PlayerResponse.model_validate(
            {
                "roundId": "r-tp-allies",
                "turnNo": 11,
                "size": [823, 823],
                "cells": corridor,
                "mice": [
                    {"id": "m1", "position": [13, 35], "speed": 5},
                    {"id": "m2", "position": [11, 30], "speed": 5, "hp": 50},
                ],
                "moves": [
                    {
                        "mouseId": "m1",
                        "action": "move",
                        "steps": 3,
                        "completed": False,
                        "reason": "teleport",
                        "position": [13, 35],
                    },
                    {
                        "mouseId": "m2",
                        "action": "move",
                        "steps": 0,
                        "completed": False,
                        "reason": "trap",
                        "position": [11, 30],
                    },
                ],
            }
        )
        strategy.world.update(s1)
        # m1: steps=3 -> last_sent_path[2] = (13, 30) learned as teleport.
        # m2: steps=0 -> prev_pos = (11, 30) learned as hatch.
        self.assertIn((13, 30), strategy.world.known_teleports)
        self.assertIn((11, 30), strategy.world.known_traps)

        # Even 12 turns later, an ally m3 routed past x=11..14 must bypass (13, 30) via (12,29)->(13,29)->(14,29)!
        s_later = PlayerResponse.model_validate(
            {
                "roundId": "r-tp-allies",
                "turnNo": 23,
                "cells": corridor,
                "mice": [{"id": "m3", "position": [12, 30], "speed": 5, "pocket": {"coins": 2}}],
            }
        )
        cmd = strategy.decide(s_later)
        path = cmd.mice[0].path or []
        self.assertNotIn([13, 30], path)
        self.assertNotIn([11, 30], path)

    def test_mouse_does_not_step_onto_visible_ball_line_or_bounce(self) -> None:
        strategy = BotStrategy(explicit_center=(411, 411))
        # Safe side corridor on y=101; ball rolling right along y=100 from (20,100) toward wall at (26,100)
        cells = [[x, 100] for x in range(18, 26)] + [[x, 101] for x in range(18, 26)]
        walls = [[26, 100]]
        s = PlayerResponse.model_validate(
            {
                "roundId": "r-ball-line",
                "turnNo": 20,
                "size": [823, 823],
                "cells": cells,
                "walls": walls,
                "mice": [{"id": "m1", "position": [22, 101], "speed": 5, "pocket": {"coins": 3}}],
                "traps": [{"type": "ball", "position": [20, 100], "facing": "right"}],
            }
        )
        cmd = strategy.decide(s)
        path = cmd.mice[0].path or []
        for step in path:
            self.assertNotIn(tuple(step), strategy.world.ball_danger_cells)

    def test_wolfpack_patrol_stays_on_outer_ring_and_picks_shared_direction(self) -> None:
        strategy = BotStrategy(explicit_center=(411, 411))
        cx, cy = 411, 411
        ring_r = 393.0
        ring_cells: set[tuple[int, int]] = set()
        for deg10 in range(-300, 301):
            ang = -math.pi / 2 + deg10 * math.pi / 1800.0
            for rad in (391.0, 392.0, 393.0, 394.0, 395.0):
                px = int(round(cx + rad * math.cos(ang)))
                py = int(round(cy + rad * math.sin(ang)))
                ring_cells.add((px, py))

        mice_payload = [
            {"id": "m_boots", "position": [411, 18], "speed": 7, "equipment": {"boots": 1}},
            {"id": "m2", "position": [412, 18], "speed": 5},
            {"id": "m3", "position": [410, 18], "speed": 5},
            {"id": "m4", "position": [411, 19], "speed": 5},
            {"id": "m5", "position": [413, 18], "speed": 5},
        ]
        s0 = PlayerResponse.model_validate(
            {
                "roundId": "r-ring-wolf",
                "turnNo": 1,
                "size": [823, 823],
                "cells": [[x, y] for x, y in ring_cells if abs(x - 411) + abs(y - 18) <= 25],
                "mice": mice_payload,
            }
        )
        cmd = strategy.decide(s0)
        self.assertIn(strategy.pack_dir, (1, -1))
        self.assertIsNotNone(strategy.world.outer_ring_radius)
        self.assertEqual(len(cmd.mice), 5)
        for mc in cmd.mice:
            self.assertTrue(mc.path)
            for p in mc.path or []:
                self.assertFalse(strategy.world.is_forbidden_labyrinth((p[0], p[1])))

    def test_ring_mice_ignore_center_and_prefer_pack_cohesion(self) -> None:
        strategy = BotStrategy(explicit_center=(411, 411))
        cells = [[x, 804] for x in range(400, 440)] + [[x, 803] for x in range(400, 440)]
        s = PlayerResponse.model_validate(
            {
                "roundId": "r-cohesion-basic",
                "turnNo": 20,
                "size": [823, 823],
                "cells": cells,
                "mice": [
                    {"id": "m1", "position": [410, 804], "speed": 5, "pocket": {"coins": 3}},
                    {"id": "m2", "position": [411, 804], "speed": 5},
                ],
            }
        )
        cmd = strategy.decide(s)
        self.assertEqual(len(cmd.mice), 2)
        for mc in cmd.mice:
            self.assertTrue(mc.path)
            # Stay in ring corridor y=803..804 instead of turning upward toward (411,411)
            self.assertGreaterEqual(mc.path[-1][1], 803)

    def test_solo_or_crippled_wolfpack_recalls_and_holds_when_instant_kill_ready(self) -> None:
        strategy = BotStrategy(explicit_center=(411, 411))
        # Two alive mice must NOT aggressively wipe-recall (preserves points against ceil(S*0.005*L))
        s_two = PlayerResponse.model_validate(
            {
                "roundId": "r-recall",
                "turnNo": 100,
                "size": [823, 823],
                "cells": [[20, 411], [21, 411], [22, 411]],
                "mice": [
                    {"id": "m1", "position": [20, 411], "hp": 30, "pocket": {"coins": 0, "cheese": 0}},
                    {"id": "m2", "position": [21, 411], "hp": 40, "pocket": {"coins": 0, "cheese": 0}},
                ],
            }
        )
        cmd_two = strategy.decide(s_two, turns_remaining_hint=400)
        self.assertFalse(bool(cmd_two.recall))

        # Only 1 crippled mouse (hp <= 30, cheese == 0) far from fights triggers anti-wipe reset when S <= 1
        s_one = PlayerResponse.model_validate(
            {
                "roundId": "r-recall-1",
                "turnNo": 120,
                "size": [823, 823],
                "cells": [[20, 411], [21, 411]],
                "mice": [
                    {"id": "m1", "position": [20, 411], "hp": 25, "pocket": {"coins": 0, "cheese": 0}},
                ],
            }
        )
        strategy.decide(s_one, turns_remaining_hint=400)
        s_one_stuck = PlayerResponse.model_validate(
            {
                "roundId": "r-recall-1",
                "turnNo": 126,
                "size": [823, 823],
                "cells": [[20, 411], [21, 411]],
                "mice": [
                    {"id": "m1", "position": [20, 411], "hp": 25, "pocket": {"coins": 0, "cheese": 0}},
                ],
            }
        )
        cmd_one = strategy.decide(s_one_stuck, turns_remaining_hint=400)
        self.assertTrue(cmd_one.recall)

        # Do NOT recall when an immediate 1-shot kill is lined up!
        s_kill = PlayerResponse.model_validate(
            {
                "roundId": "r-no-recall-kill",
                "turnNo": 100,
                "size": [823, 823],
                "cells": [[x, 411] for x in range(18, 28)],
                "mice": [
                    {"id": "m1", "position": [20, 411], "facing": "right", "hp": 100, "dashCooldown": 0},
                ],
                "enemy": [
                    {
                        "id": "e_frag",
                        "position": [23, 411],
                        "facing": "right",
                        "hp": 20,
                        "immunityTurns": 0,
                        "seenBy": ["m1"],
                    }
                ],
            }
        )
        cmd_k = strategy.decide(s_kill, turns_remaining_hint=400)
        self.assertIsNone(cmd_k.recall)
        self.assertEqual(cmd_k.mice[0].target, "e_frag")

        limiter = SlidingWindowRateLimiter(max_requests=3, window_sec=0.3)
        limiter.acquire()
        limiter.acquire()
        self.assertGreater(limiter.time_until_n_slots_free(2), 0.1)

    def test_api_protocol_compatibility_823x823(self) -> None:
        strategy = BotStrategy()
        s = PlayerResponse.model_validate(
            {
                "roundId": "r-proto",
                "turnNo": 1,
                "nextTurnIn": 1.48,
                "size": [823, 823],
                "cells": [[x, 411] for x in range(15, 25)],
                "mice": [{"id": "m1", "position": [15, 411], "speed": 5}],
            }
        )
        cmd = strategy.decide(s)
        self.assertEqual(strategy.world.estimated_center, (411, 411))
        payload = cmd.to_payload()
        self.assertEqual(payload["roundId"], "r-proto")
        self.assertEqual(payload["turnNo"], 1)
        self.assertIsInstance(payload["mice"], list)
        self.assertEqual(payload["mice"][0]["id"], "m1")

    def test_performance_benchmark_150_turns_823x823_5_mice(self) -> None:
        strategy = BotStrategy()
        cx, cy = 411, 411
        # Simulate 150 turns on an 823x823 maze where 5 mice expand walkable territory to ~5,000+ cells.
        # Build a realistic grid of corridors + intersections in the [20..420, 20..420] quadrant.
        full_walkable: set[tuple[int, int]] = set()
        for y in range(20, 420, 3):
            for x in range(20, 420):
                full_walkable.add((x, y))
        for x in range(20, 420, 4):
            for y in range(20, 420):
                full_walkable.add((x, y))
        # Add spawn room around (20, 20)
        for x in range(18, 25):
            for y in range(18, 25):
                full_walkable.add((x, y))

        mice_pos = [[20, 20], [21, 20], [20, 21], [21, 21], [22, 20]]
        timings_ms: list[float] = []
        import math as _m

        for t in range(1, 151):
            vis_cells: set[tuple[int, int]] = set()
            vis_walls: set[tuple[int, int]] = set()
            for mx, my in mice_pos:
                for dx in range(-6, 7):
                    for dy in range(-6, 7):
                        if abs(dx) + abs(dy) <= 7:
                            c = (mx + dx, my + dy)
                            if c in full_walkable:
                                vis_cells.add(c)
                            else:
                                vis_walls.add(c)

            state = PlayerResponse.model_validate(
                {
                    "roundId": "r-bench-823",
                    "turnNo": t,
                    "nextTurnIn": 1.48,
                    "size": [823, 823],
                    "cells": [[x, y] for x, y in vis_cells],
                    "walls": [[x, y] for x, y in vis_walls],
                    "coins": [[20 + (t % 20) * 10, 20 + (t % 15) * 9]],
                    "mice": [
                        {
                            "id": f"m{i}",
                            "position": mice_pos[i],
                            "speed": 7 if i == 0 else 5,
                            "hp": 100,
                            "equipment": {"boots": 1} if i == 0 else {},
                            "pocket": {"coins": 2 if i == 1 and t >= 25 else 0, "cheese": 1},
                        }
                        for i in range(5)
                    ],
                }
            )
            t0 = time.perf_counter()
            cmd = strategy.decide(state)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            timings_ms.append(dt_ms)

            # Move mice along planned paths (simulating live turn advancement)
            cmd_by_id = {cm.id: cm for cm in cmd.mice}
            for i in range(5):
                cm = cmd_by_id.get(f"m{i}")
                if cm and cm.path:
                    for step in cm.path:
                        sc = (step[0], step[1])
                        if sc in full_walkable:
                            mice_pos[i] = [sc[0], sc[1]]
                        else:
                            break
                # Keep revealing fresh parts of the huge maze too so walkable grows to thousands
                if t % 5 == 0 and mice_pos[i][0] < 380:
                    mice_pos[i] = [mice_pos[i][0], mice_pos[i][1]]
            # Also inject incremental corridor exploration batches so total walkable hits ~5000+
            if len(strategy.world.walkable_cells) < 5500:
                extra_chunk = [[20 + ((t * 7 + k) % 390), 20 + (((t * 11 + k * 3) // 4) * 3) % 390] for k in range(35)]
                for ex, ey in extra_chunk:
                    if (ex, ey) in full_walkable:
                        strategy.world.walkable_cells.add((ex, ey))
                        strategy.world.known_cells.add((ex, ey))

        # Also verify PDF ball speed=4 is inferred accurately across 2 turns
        w4 = WorldMemory()
        w4.update(
            PlayerResponse.model_validate(
                {
                    "roundId": "r-b4",
                    "turnNo": 10,
                    "cells": [[x, 10] for x in range(10, 30)],
                    "mice": [{"id": "m1", "position": [10, 10]}],
                    "traps": [{"type": "ball", "position": [12, 10], "facing": "right", "active": True}],
                }
            )
        )
        w4.update(
            PlayerResponse.model_validate(
                {
                    "roundId": "r-b4",
                    "turnNo": 11,
                    "cells": [[x, 10] for x in range(10, 30)],
                    "mice": [{"id": "m1", "position": [10, 10]}],
                    "traps": [{"type": "ball", "position": [16, 10], "facing": "right", "active": True}],
                }
            )
        )
        self.assertEqual(len(w4.tracked_balls), 1)
        self.assertTrue(w4.tracked_balls[0].speed_known)
        self.assertEqual(w4.tracked_balls[0].speed, 4)

        avg_ms = sum(timings_ms) / len(timings_ms)
        max_ms = max(timings_ms)
        self.assertLess(avg_ms, 50.0, f"Average decide() too slow: {avg_ms:.2f}ms")
        self.assertLess(max_ms, 80.0, f"Max decide() exceeded 80ms cap: {max_ms:.2f}ms")
        _ = _m.pi


class TestStage1VerifiedSafeRespawnAndHazards(unittest.TestCase):
    def test_fragile_mouse_follows_verified_safe_lane_on_ring_and_ignores_unverified_bag(self) -> None:
        strategy = BotStrategy(explicit_center=(411, 411))
        # Outer ring 2-wide strip along y=803..804 (r ~ 392.5): verified lane y=803 vs unverified bag at [432, 804]
        cells = [[x, 803] for x in range(415, 437)] + [[x, 804] for x in range(415, 437)]
        s0 = PlayerResponse.model_validate(
            {
                "roundId": "r-vsafe",
                "turnNo": 24,
                "size": [823, 823],
                "cells": cells,
                "bags": [{"position": [432, 804], "armor": 1}],
                "mice": [{"id": "m1", "position": [435, 804], "hp": 50, "speed": 5, "equipment": {"cap": 0}}],
                "enemy": [
                    {
                        "id": "e1",
                        "position": [415, 803],
                        "walked": [[x, 803] for x in range(415, 437)],
                    }
                ],
            }
        )
        cmd = strategy.decide(s0)
        self.assertIn((430, 803), strategy.world.verified_safe_cells)
        self.assertNotIn((432, 804), strategy.world.verified_safe_cells)

        path = cmd.mice[0].path or []
        self.assertTrue(path)
        self.assertNotIn([432, 804], path)
        self.assertTrue(all(step[1] == 803 for step in path), f"Expected verified lane y=803, got {path}")

    def test_wave_respawn_with_same_uuids_isolates_component_and_exits_spawn_cleanly(self) -> None:
        strategy = BotStrategy(explicit_center=(411, 411))
        uuids = ["u1", "u2", "u3", "u4", "u5"]

        # Wave 1: open an old sector around [480, 750], then wipe to 0 mice.
        old_cells = [[x, y] for x in range(475, 490) for y in range(745, 756)]
        s_w1 = PlayerResponse.model_validate(
            {
                "roundId": "r-respawn",
                "turnNo": 200,
                "size": [823, 823],
                "cells": old_cells,
                "coins": [[485, 750]],
                "mice": [
                    {"id": uid, "position": [478 + i, 750], "speed": 5, "hp": 100, "pocket": {"coins": 2}}
                    for i, uid in enumerate(uuids)
                ],
            }
        )
        strategy.decide(s_w1)
        old_frontiers_snapshot = {f for f in strategy.world.open_frontier_cells if f[0] >= 470}
        self.assertTrue(old_frontiers_snapshot)

        # Turn 285..289: 0 alive mice
        for t in (285, 289):
            strategy.decide(
                PlayerResponse.model_validate({"roundId": "r-respawn", "turnNo": t, "size": [823, 823], "mice": []})
            )

        # Turn 290: exact same 5 UUIDs respawn at [9..15, 378..379] with dead-end pocket left at [8..10, 378..379]
        # and exit tunnel right through [15..25, 379], just like log 18539.
        spawn_sector_cells = (
            [[8, 378], [8, 379], [9, 378], [9, 379], [10, 378], [10, 379], [11, 379], [12, 379]]
            + [[x, 379] for x in range(13, 30)]
            + [[18, y] for y in range(375, 384)]
        )
        spawn_walls = [
            [7, 378], [7, 379], [8, 377], [9, 377], [10, 377],
            [11, 378], [12, 378], [13, 378], [14, 378], [15, 378], [16, 378],
            [11, 380], [12, 380], [13, 380], [14, 380], [15, 380], [16, 380],
        ]
        spawn_positions = [[15, 379], [14, 379], [13, 379], [9, 378], [9, 379]]
        s_w2 = PlayerResponse.model_validate(
            {
                "roundId": "r-respawn",
                "turnNo": 290,
                "size": [823, 823],
                "cells": spawn_sector_cells,
                "walls": spawn_walls,
                "mice": [
                    {"id": uuids[i], "position": spawn_positions[i], "speed": 5, "hp": 100}
                    for i in range(5)
                ],
            }
        )
        cmd = strategy.decide(s_w2)
        self.assertTrue(strategy.world.wave_respawned_this_turn)
        self.assertEqual(len(cmd.mice), 5)

        for mc in cmd.mice:
            self.assertIsNotNone(mc.path, f"Mouse {mc.id} got empty command without path on respawn!")
            assert mc.path is not None
            self.assertGreaterEqual(len(mc.path), 1)
            # No mouse may stop inside or backtrack into the dead-end spawn corner [8..10, 379]
            self.assertNotIn(tuple(mc.path[-1]), {(8, 379), (9, 379), (10, 379), (8, 378), (9, 378)})
            # No mouse routes toward old disconnected sector [480, 750]
            self.assertLess(mc.path[-1][0], 100)

        # Simulate turn 291: first 3 left to [18..20, 379] (immunity=4), other 2 still at [13, 379] & [14, 379] inside neck.
        s_w2_next = PlayerResponse.model_validate(
            {
                "roundId": "r-respawn",
                "turnNo": 291,
                "size": [823, 823],
                "cells": spawn_sector_cells,
                "walls": spawn_walls,
                "mice": [
                    {"id": "u1", "position": [20, 379], "speed": 5, "hp": 100, "immunityTurns": 4},
                    {"id": "u2", "position": [19, 379], "speed": 5, "hp": 100, "immunityTurns": 4},
                    {"id": "u3", "position": [18, 379], "speed": 5, "hp": 100, "immunityTurns": 4},
                    {"id": "u4", "position": [13, 379], "speed": 5, "hp": 100, "immunityTurns": 0},
                    {"id": "u5", "position": [14, 379], "speed": 5, "hp": 100, "immunityTurns": 0},
                ],
            }
        )
        cmd_next = strategy.decide(s_w2_next)
        for mc in cmd_next.mice:
            self.assertIsNotNone(mc.path, f"Mouse {mc.id} got empty path in spawn tunnel at t=291!")
            assert mc.path is not None
            self.assertGreaterEqual(len(mc.path), 1)

    def test_trap_teleport_shortcut_vs_block_and_ball_corridor(self) -> None:
        strategy = BotStrategy(explicit_center=(411, 411))
        cells = [[x, 50] for x in range(10, 35)] + [[x, 300] for x in range(295, 315)]
        walls = [[28, 50]]

        # Turn 10: record planned paths for m1 (teleport shortcut), m2 (hatch trap), m3 (bad teleport).
        s0 = PlayerResponse.model_validate(
            {
                "roundId": "r-hazards-s1",
                "turnNo": 10,
                "size": [823, 823],
                "cells": cells,
                "walls": walls,
                "mice": [
                    {"id": "m1", "position": [10, 50], "speed": 5},
                    {"id": "m2", "position": [10, 50], "speed": 5},
                    {"id": "m3", "position": [20, 50], "speed": 5},
                ],
            }
        )
        world_only = WorldMemory(explicit_center=(411, 411), outer_ring_only_mode=False)
        world_only.update(s0)
        world_only.record_sent_commands(
            {
                "m1": [(11, 50), (12, 50), (13, 50)],
                "m2": [(14, 50), (15, 50), (16, 50)],
                "m3": [(21, 50), (22, 50)],
            },
            turn_no=10,
        )

        s1 = PlayerResponse.model_validate(
            {
                "roundId": "r-hazards-s1",
                "turnNo": 11,
                "size": [823, 823],
                "cells": cells,
                "walls": walls,
                "mice": [
                    {"id": "m1", "position": [300, 300], "speed": 5},
                    {"id": "m2", "position": [16, 50], "speed": 5, "hp": 50},
                    {"id": "m3", "position": [15, 50], "speed": 5},
                ],
                "traps": [{"type": "ball", "position": [23, 50], "facing": "right"}],
                "moves": [
                    {"mouseId": "m1", "action": "move", "steps": 2, "completed": False, "reason": "teleport", "position": [300, 300]},
                    {"mouseId": "m2", "action": "move", "steps": 3, "completed": False, "reason": "trap", "position": [16, 50]},
                    {"mouseId": "m3", "action": "move", "steps": 2, "completed": False, "reason": "teleport", "position": [15, 50]},
                ],
            }
        )
        world_only.update(s1)

        self.assertIn((11, 50), world_only.verified_safe_cells)
        self.assertIn((14, 50), world_only.verified_safe_cells)
        self.assertIn((15, 50), world_only.verified_safe_cells)
        self.assertNotIn((16, 50), world_only.verified_safe_cells)
        self.assertIn((16, 50), world_only.known_traps)
        self.assertNotIn((12, 50), world_only.verified_safe_cells)
        self.assertEqual(world_only.teleport_links.get((12, 50)), (300, 300))
        self.assertIn((22, 50), world_only.known_teleports)
        self.assertNotIn((22, 50), world_only.teleport_links)

        for bx in range(23, 28):
            self.assertIn((bx, 50), world_only.ball_danger_cells)

        # In Wolfpack mode, teleports stay blocked so pack isn't thrown off the ring
        strategy.world.update(s0)
        strategy.world.record_sent_commands({"m1": [(11, 50), (12, 50), (13, 50)]}, turn_no=10)
        strategy.world.update(s1)
        self.assertIn((12, 50), strategy.world.known_teleports)
        self.assertIn((16, 50), strategy.world.known_traps)


class TestWolfpackStrategy(unittest.TestCase):
    @staticmethod
    def _build_outer_ring_cells(cx: int = 411, cy: int = 411) -> set[tuple[int, int]]:
        cells: set[tuple[int, int]] = set()
        for deg10 in range(0, 3600, 3):
            ang = deg10 * math.pi / 1800.0
            for rad in (391.0, 392.0, 393.0, 394.0, 395.0):
                px = int(round(cx + rad * math.cos(ang)))
                py = int(round(cy + rad * math.sin(ang)))
                cells.add((px, py))
                cells.add((px + 1, py))
                cells.add((px, py + 1))
        return cells

    def test_wolfpack_focus_fire_finishes_wounded_and_sync_strikes(self) -> None:
        strategy = BotStrategy(explicit_center=(411, 411))
        # Wide ring corridor around [415..445, 799..806] (r ~ 392)
        cells = [[x, y] for x in range(415, 445) for y in range(799, 807)]
        mice = [
            {"id": "m0", "position": [421, 803], "facing": "right", "hp": 100, "dashCooldown": 0},
            {"id": "m1", "position": [420, 802], "facing": "right", "hp": 100, "dashCooldown": 0},
            {"id": "m2", "position": [432, 801], "facing": "down", "hp": 100, "dashCooldown": 0},
            {"id": "m3", "position": [434, 804], "facing": "left", "hp": 100, "dashCooldown": 0},
            {"id": "m4", "position": [419, 805], "facing": "up", "hp": 100, "dashCooldown": 0},
        ]
        # 30-HP wounded enemy at [425, 803] AND 100-HP enemy (facing right) at [431, 804] with open flanks
        enemies = [
            {
                "id": "e_wounded",
                "teamId": "tA",
                "position": [425, 803],
                "facing": "down",
                "hp": 30,
                "dashCooldown": 1,
                "immunityTurns": 0,
                "seenBy": ["m0", "m1", "m2", "m3", "m4"],
            },
            {
                "id": "e_full",
                "teamId": "tB",
                "position": [431, 804],
                "facing": "right",
                "hp": 100,
                "dashCooldown": 1,
                "immunityTurns": 0,
                "seenBy": ["m0", "m1", "m2", "m3", "m4"],
            },
        ]
        s = PlayerResponse.model_validate(
            {
                "roundId": "r-wolf-ff",
                "turnNo": 20,
                "size": [823, 823],
                "cells": cells,
                "mice": mice,
                "enemy": enemies,
            }
        )
        cmd = strategy.decide(s)
        dashes_on_wounded = [c for c in cmd.mice if c.target == "e_wounded"]
        dashes_on_full = [c for c in cmd.mice if c.target == "e_full"]
        # 1 attacker cleanly finishes the 30-HP wounded enemy without 5-mouse overkill
        self.assertEqual(len(dashes_on_wounded), 1)
        # Only 2 attackers can reach 100-HP e_full (50 dmg < 100 HP) -> strict lethality forbids non-lethal burst!
        self.assertEqual(len(dashes_on_full), 0)

        # Remaining moving wolves intercept/encircle e_full (not chasing doomed e_wounded)
        for c in cmd.mice:
            if c.target is None and c.path:
                self.assertGreaterEqual(c.path[-1][0], 420)

        # When e_full drops to 50 HP (reachable 30+20 = 50), 2 distinct wolves execute synced lethal kill with unique stop_cells
        enemies[1]["hp"] = 50
        s_lethal_sync = PlayerResponse.model_validate(
            {"roundId": "r-wolf-ff2", "turnNo": 20, "size": [823, 823], "cells": cells, "mice": mice, "enemy": enemies}
        )
        cmd_ls = BotStrategy(explicit_center=(411, 411)).decide(s_lethal_sync)
        dashes_sync = [c for c in cmd_ls.mice if c.target == "e_full"]
        self.assertEqual(len(dashes_sync), 2)
        stop_cells_full = [tuple(c.path[-2]) for c in dashes_sync if c.path and len(c.path) >= 2]
        self.assertEqual(len(stop_cells_full), len(set(stop_cells_full)))

    def test_wolfpack_ignores_immunity_armor_solo_and_avoids_suicide_dash(self) -> None:
        strategy = BotStrategy(explicit_center=(411, 411))
        cells = [[x, y] for x in range(410, 445) for y in range(801, 806)]

        # 1) 1 our mouse vs 3 healthy 100-HP enemies -> must NOT suicide dash!
        s_1v3 = PlayerResponse.model_validate(
            {
                "roundId": "r-wolf-imm",
                "turnNo": 20,
                "size": [823, 823],
                "cells": cells,
                "mice": [{"id": "m1", "position": [415, 803], "facing": "right", "hp": 100, "dashCooldown": 0}],
                "enemy": [
                    {"id": f"e{i}", "teamId": "tB", "position": [419 + i, 803 + (i % 2)], "facing": "left", "hp": 100, "dashCooldown": 0, "immunityTurns": 0, "seenBy": ["m1"]}
                    for i in range(3)
                ],
            }
        )
        cmd_1v3 = strategy.decide(s_1v3)
        self.assertTrue(all(c.target is None for c in cmd_1v3.mice))

        # 2) Enemy with immunityTurns == 3 -> ignored (no dash, no target lock)
        s_imm3 = PlayerResponse.model_validate(
            {
                "roundId": "r-wolf-imm3",
                "turnNo": 21,
                "size": [823, 823],
                "cells": cells,
                "mice": [{"id": "m1", "position": [415, 803], "facing": "right", "hp": 100, "dashCooldown": 0}],
                "enemy": [
                    {"id": "e_imm3", "position": [418, 803], "facing": "up", "hp": 10, "immunityTurns": 3, "seenBy": ["m1"]}
                ],
            }
        )
        cmd_imm3 = strategy.decide(s_imm3)
        self.assertIsNone(cmd_imm3.mice[0].target)
        self.assertNotEqual(strategy.primary_target_id, "e_imm3")

        # 3) Enemy with immunityTurns == 1 -> shadow/intercept without spending dash!
        s_imm1 = PlayerResponse.model_validate(
            {
                "roundId": "r-wolf-imm1",
                "turnNo": 22,
                "size": [823, 823],
                "cells": cells,
                "mice": [{"id": "m1", "position": [415, 803], "facing": "right", "hp": 100, "dashCooldown": 0}],
                "enemy": [
                    {"id": "e_imm1", "position": [423, 803], "facing": "right", "hp": 30, "immunityTurns": 1, "seenBy": ["m1"]}
                ],
            }
        )
        cmd_imm1 = strategy.decide(s_imm1)
        self.assertIsNone(cmd_imm1.mice[0].target)
        self.assertTrue(cmd_imm1.mice[0].path)

        # 4) Armored 40-HP enemy with only 1 attacker able to hit -> NOT wasted solo dash (1st hit absorbed by armor!)
        s_armor = PlayerResponse.model_validate(
            {
                "roundId": "r-wolf-arm",
                "turnNo": 23,
                "size": [823, 823],
                "cells": cells,
                "mice": [{"id": "m1", "position": [415, 803], "facing": "right", "hp": 100, "dashCooldown": 0}],
                "enemy": [
                    {"id": "e_arm", "position": [419, 803], "facing": "right", "hp": 40, "equipment": {"armor": 1}, "dashCooldown": 1, "immunityTurns": 0, "seenBy": ["m1"]}
                ],
            }
        )
        cmd_arm = strategy.decide(s_armor)
        self.assertIsNone(cmd_arm.mice[0].target)

    def test_wolfpack_outer_ring_retention_cohesion_spawn_block_and_respawn(self) -> None:
        strategy = BotStrategy(explicit_center=(411, 411))
        cx, cy = 411, 411
        ring_cells = self._build_outer_ring_cells(cx, cy)
        # Spawn 1 alcove outside ring near [411, 12] (r=399) + deep labyrinth branch inside [411..412, 25..90]
        spawn_pocket = {(411, y) for y in range(12, 18)} | {(412, y) for y in range(12, 18)}
        labyrinth_branch = {(411, y) for y in range(25, 90)} | {(412, y) for y in range(25, 90)}
        all_walkable = ring_cells | spawn_pocket | labyrinth_branch

        uuids = ["w0", "w1", "w2", "w3", "w4"]
        mice = [
            {"id": uuids[i], "position": [411 + (i % 2), 13 + (i // 2)], "speed": 5, "hp": 100, "immunityTurns": 0}
            for i in range(5)
        ]

        # Simulate 15 turns exiting spawn onto ring and patrolling together along outer ring
        for t in range(1, 16):
            vis_cells = set()
            for mp in mice:
                mx, my = mp["position"]
                for dx in range(-15, 16):
                    for dy in range(-15, 16):
                        if (mx + dx, my + dy) in all_walkable:
                            vis_cells.add((mx + dx, my + dy))
            # Inject an enemy spawn pocket blockage ahead at turn 6 to test reason="spawn"
            moves_payload = []
            if t == 6:
                block_pt = [mice[0]["position"][0], mice[0]["position"][1]]
                strategy.world.record_sent_commands(
                    {"w0": [(block_pt[0] + 1, block_pt[1])]}, turn_no=5
                )
                moves_payload.append(
                    {"mouseId": "w0", "action": "move", "steps": 0, "completed": False, "reason": "spawn", "position": block_pt}
                )
            s = PlayerResponse.model_validate(
                {
                    "roundId": "r-wolf-ring",
                    "turnNo": t,
                    "size": [823, 823],
                    "cells": [[x, y] for x, y in vis_cells],
                    "mice": mice,
                    "moves": moves_payload,
                }
            )
            cmd = strategy.decide(s)
            self.assertEqual(len(cmd.mice), 5)
            for mc in cmd.mice:
                self.assertTrue(mc.path, f"Mouse {mc.id} stalled at turn {t}")
                for step in mc.path or []:
                    self.assertFalse(
                        strategy.world.is_forbidden_labyrinth((step[0], step[1])),
                        f"Entered forbidden labyrinth at {step} on t={t}",
                    )
            cmd_by_id = {c.id: c for c in cmd.mice}
            for mp in mice:
                p = cmd_by_id[mp["id"]].path
                if p:
                    mp["position"] = list(p[-1])
                mp["immunityTurns"] = max(0, mp["immunityTurns"] - 1) if t >= 3 else 4

        self.assertIsNotNone(strategy.world.outer_ring_radius)
        self.assertGreaterEqual(strategy.world.outer_ring_radius or 0.0, 385.0)
        # Check pack cohesion spread along ring stays compact (<= 14 cells after full wave roll)
        thetas = [math.atan2(mp["position"][1] - cy, mp["position"][0] - cx) for mp in mice]
        ang_span = max(_wrap_span := [abs((t1 - t2 + math.pi) % (2 * math.pi) - math.pi) for t1 in thetas for t2 in thetas])
        self.assertLessEqual(ang_span * (strategy.world.outer_ring_radius or 393.0), 16.0)

        # Wipe 0 alive mice -> Respawn all 5 same UUIDs at bottom outer edge [431, 810]
        strategy.decide(
            PlayerResponse.model_validate({"roundId": "r-wolf-ring", "turnNo": 20, "size": [823, 823], "mice": []})
        )
        bot_spawn = {(431, y) for y in range(803, 812)} | {(432, y) for y in range(803, 812)}
        vis2 = (
            [[x, y] for x, y in bot_spawn]
            + [[x, y] for x, y in ring_cells if abs(x - 431) <= 25 and y >= 785]
        )
        mice_w2 = [
            {"id": uuids[i], "position": [431 + (i % 2), 808 + (i // 2)], "speed": 5, "hp": 100}
            for i in range(5)
        ]
        cmd_w2 = strategy.decide(
            PlayerResponse.model_validate(
                {"roundId": "r-wolf-ring", "turnNo": 21, "size": [823, 823], "cells": vis2, "mice": mice_w2}
            )
        )
        self.assertTrue(strategy.world.wave_respawned_this_turn)
        self.assertEqual(len(cmd_w2.mice), 5)
        for mc in cmd_w2.mice:
            self.assertTrue(mc.path)
            self.assertGreater(mc.path[-1][1], 700)

    def test_wolfpack_wounded_protection_and_armored_two_hit_burst(self) -> None:
        strategy = BotStrategy(explicit_center=(411, 411))
        cells = [[x, y] for x in range(415, 445) for y in range(800, 806)]
        # Wounded m_fragile (hp=25, armor=0) must NOT dash healthy enemy with dashCooldown==0, and kites back
        s_kite = PlayerResponse.model_validate(
            {
                "roundId": "r-kite",
                "turnNo": 20,
                "size": [823, 823],
                "cells": cells,
                "mice": [
                    {"id": "m_fragile", "position": [425, 803], "facing": "right", "hp": 25, "dashCooldown": 0},
                    {"id": "m_tank", "position": [420, 803], "facing": "right", "hp": 100, "dashCooldown": 0},
                ],
                "enemy": [
                    {"id": "e_ready", "position": [428, 803], "facing": "left", "hp": 80, "dashCooldown": 0, "immunityTurns": 0, "seenBy": ["m_fragile"]}
                ],
            }
        )
        cmd = strategy.decide(s_kite)
        m_frag = next(c for c in cmd.mice if c.id == "m_fragile")
        self.assertIsNone(m_frag.target)
        if m_frag.path:
            # Moves away from e_ready [428, 803] toward pack/backline (< 425)
            self.assertLess(m_frag.path[-1][0], 425)

    def test_wolfpack_benchmark_150_turns_5_mice_10_enemies(self) -> None:
        strategy = BotStrategy()
        cx, cy = 411, 411
        ring_cells = self._build_outer_ring_cells(cx, cy)
        # Also populate explored inner labyrinth cells so benchmark verifies O(1) forbidden-zone filtering at scale
        inner_cells = {(x, y) for x in range(100, 380, 4) for y in range(100, 700, 4)}
        all_walk = ring_cells | inner_cells
        ring_list = sorted(c for c in ring_cells if abs(math.hypot(c[0] - cx, c[1] - cy) - 393.0) <= 1.2)
        ring_list.sort(key=lambda c: math.atan2(c[1] - cy, c[0] - cx))

        mice_pos = [[20, 411], [20, 412], [21, 411], [21, 412], [20, 410]]
        timings_ms: list[float] = []

        for t in range(1, 151):
            vis_cells = {c for mx, my in mice_pos for c in all_walk if abs(c[0] - mx) <= 10 and abs(c[1] - my) <= 10}
            # Place 10 active moving enemies along the outer ring near the pack
            enemies_payload = []
            base_idx = (t * 2) % len(ring_list)
            for k in range(10):
                ep = ring_list[(base_idx + k * 7) % len(ring_list)]
                enemies_payload.append(
                    {
                        "id": f"e{k}",
                        "teamId": f"team{k % 3}",
                        "position": [ep[0], ep[1]],
                        "facing": "down" if k % 2 == 0 else "right",
                        "hp": 100 if k % 3 != 0 else 40,
                        "dashCooldown": k % 3,
                        "immunityTurns": 0,
                        "equipment": {"armor": 1 if k == 2 else 0},
                        "seenBy": ["m0", "m1", "m2"],
                        "walked": [[ep[0], ep[1]]],
                    }
                )
            state = PlayerResponse.model_validate(
                {
                    "roundId": "r-wolf-bench",
                    "turnNo": t,
                    "nextTurnIn": 1.48,
                    "size": [823, 823],
                    "cells": [[x, y] for x, y in vis_cells],
                    "cheese": [[mice_pos[0][0] + 1, mice_pos[0][1]]],
                    "mice": [
                        {
                            "id": f"m{i}",
                            "position": mice_pos[i],
                            "facing": "down",
                            "speed": 7 if i == 0 else 5,
                            "hp": 100 if i != 2 else 40,
                            "dashCooldown": 0 if i % 2 == 0 else 1,
                            "equipment": {"boots": 1} if i == 0 else {},
                            "pocket": {"cheese": 1},
                        }
                        for i in range(5)
                    ],
                    "enemy": enemies_payload,
                }
            )
            t0 = time.perf_counter()
            cmd = strategy.decide(state)
            timings_ms.append((time.perf_counter() - t0) * 1000.0)
            by_id = {c.id: c for c in cmd.mice}
            for i in range(5):
                cm = by_id.get(f"m{i}")
                if cm and cm.target is None and cm.path:
                    for stp in cm.path:
                        sc = (stp[0], stp[1])
                        if sc in all_walk:
                            mice_pos[i] = [sc[0], sc[1]]
                        else:
                            break

        # Also verify PDF ball speed=4 is inferred accurately across 2 turns
        w4 = WorldMemory()
        w4.update(
            PlayerResponse.model_validate(
                {
                    "roundId": "r-b4",
                    "turnNo": 10,
                    "cells": [[x, 10] for x in range(10, 30)],
                    "mice": [{"id": "m1", "position": [10, 10]}],
                    "traps": [{"type": "ball", "position": [12, 10], "facing": "right", "active": True}],
                }
            )
        )
        w4.update(
            PlayerResponse.model_validate(
                {
                    "roundId": "r-b4",
                    "turnNo": 11,
                    "cells": [[x, 10] for x in range(10, 30)],
                    "mice": [{"id": "m1", "position": [10, 10]}],
                    "traps": [{"type": "ball", "position": [16, 10], "facing": "right", "active": True}],
                }
            )
        )
        self.assertEqual(len(w4.tracked_balls), 1)
        self.assertTrue(w4.tracked_balls[0].speed_known)
        self.assertEqual(w4.tracked_balls[0].speed, 4)

        avg_ms = sum(timings_ms) / len(timings_ms)
        max_ms = max(timings_ms)
        self.assertLess(avg_ms, 40.0, f"Wolfpack average decide() too slow: {avg_ms:.2f}ms")
        self.assertLess(max_ms, 80.0, f"Wolfpack max decide() exceeded 80ms cap: {max_ms:.2f}ms")

    def test_legal_dash_facing_seenby_and_range_rules(self) -> None:
        walkable = {(x, y) for x in range(410, 435) for y in range(800, 807)}
        strategy = BotStrategy(explicit_center=(411, 411))

        # 1) Wrong facing -> plan_legal_dash returns None if stop_cell cannot be reached/facing mismatched
        s_bad_face = PlayerResponse.model_validate(
            {
                "roundId": "r-dash-legal",
                "turnNo": 10,
                "size": [823, 823],
                "cells": [[x, y] for x, y in walkable if not (x == 420 and y == 803)],
                "walls": [[420, 803]],
                "mice": [{"id": "m1", "position": [415, 803], "facing": "down", "hp": 100, "dashCooldown": 0}],
                "enemy": [
                    {
                        "id": "e1",
                        "position": [420, 802],
                        "facing": "right",
                        "hp": 30,
                        "dashCooldown": 1,
                        "immunityTurns": 0,
                        "seenBy": ["m1"],
                    }
                ],
            }
        )
        # m1 faces down: stop_cell = (420, 802) - (0, +1) = (420, 801). Reachable with turning path, damage=30.
        # But if m1 faces up: stop_cell = (420, 802) - (0, -1) = (420, 803) which is a WALL -> MUST fail!
        s_bad_face.mice[0].facing = "up"
        m0 = s_bad_face.mice[0]
        e0 = s_bad_face.enemy[0]
        self.assertIsNone(plan_legal_dash(m0, e0, walkable - {(420, 803)}, {(420, 803)}, allow_boost=False))

        # Full strategy must NOT emit an invalid dash when facing leads to blocked stop_cell
        cmd_bad = strategy.decide(s_bad_face)
        self.assertIsNone(cmd_bad.mice[0].target)

        # 2) Missing seenBy -> plan_legal_dash MUST reject even if 1 step away
        m_right = m0.model_copy(update={"facing": "right", "position": [419, 802]})
        e_unseen = e0.model_copy(update={"seenBy": []})
        self.assertIsNone(plan_legal_dash(m_right, e_unseen, walkable, set(), allow_boost=True))

        # 3) Exact invariants on valid 8-step dash and 11-step boosted dash (+2 boots)
        e_seen = e0.model_copy(update={"position": [428, 802], "facing": "right", "seenBy": ["m1"]})
        m_far = m0.model_copy(update={"position": [419, 802], "facing": "right", "pocket": MousePocket(cheese=1, coins=0)})
        # Distance to stop_cell (427, 802) is 8 <= 8: must NOT set boost=True!
        res_base = plan_legal_dash(m_far, e_seen, walkable, set(), allow_boost=True)
        self.assertIsNotNone(res_base)
        assert res_base is not None
        p_base, boost_base, dmg_base, stop_base = res_base
        self.assertEqual(stop_base, (427, 802))
        self.assertEqual(p_base[-1], (428, 802))
        self.assertEqual(p_base[-2], (427, 802))
        self.assertFalse(boost_base)
        self.assertEqual(dmg_base, 50)
        self.assertEqual(len(p_base) - 1, 8)

        # Move enemy to [430, 802]: stop_cell (429, 802) is 10 steps away (> 8 base, <= 11 boosted)
        e_far = e_seen.model_copy(update={"position": [430, 802]})
        self.assertIsNone(plan_legal_dash(m_far, e_far, walkable, set(), allow_boost=False))
        res_boost = plan_legal_dash(m_far, e_far, walkable, set(), allow_boost=True)
        self.assertIsNotNone(res_boost)
        assert res_boost is not None
        p_boost, use_boost, dmg_boost, stop_boost = res_boost
        self.assertTrue(use_boost)
        self.assertEqual(len(p_boost) - 1, 10)
        self.assertEqual((p_boost[-1][0] - p_boost[-2][0], p_boost[-1][1] - p_boost[-2][1]), dir_vec("right", -1))

    def test_backstab_oneshot_without_armor_vs_with_armor(self) -> None:
        cells = [[x, y] for x in range(410, 435) for y in range(801, 806)]

        # 1) Never allow 2 allies with the same facing to double-collide on identical stop_cell
        s_same_dir = PlayerResponse.model_validate(
            {
                "roundId": "r-bs-same",
                "turnNo": 20,
                "size": [823, 823],
                "cells": cells,
                "mice": [
                    {"id": "m1", "position": [415, 803], "facing": "right", "hp": 100, "dashCooldown": 0},
                    {"id": "m2", "position": [416, 802], "facing": "right", "hp": 100, "dashCooldown": 0},
                ],
                "enemy": [
                    {
                        "id": "e_target",
                        "position": [421, 803],
                        "facing": "right",
                        "hp": 100,
                        "dashCooldown": 0,
                        "immunityTurns": 0,
                        "seenBy": ["m1", "m2"],
                    }
                ],
            }
        )
        cmd_same = BotStrategy(explicit_center=(411, 411)).decide(s_same_dir)
        stop_cells_same = [tuple(c.path[-2]) for c in cmd_same.mice if c.target == "e_target" and c.path]
        self.assertEqual(len(stop_cells_same), len(set(stop_cells_same)))
        self.assertLessEqual(len(stop_cells_same), 1)

        # 2) Unarmored 80-HP kill with distinct facings (50 backstab + 30 side = 80) -> BOTH dash!
        s_no_armor = PlayerResponse.model_validate(
            {
                "roundId": "r-bs-clean",
                "turnNo": 21,
                "size": [823, 823],
                "cells": cells,
                "mice": [
                    {"id": "m1", "position": [416, 803], "facing": "right", "hp": 100, "dashCooldown": 0},
                    {"id": "m2", "position": [421, 801], "facing": "down", "hp": 100, "dashCooldown": 0},
                ],
                "enemy": [
                    {
                        "id": "e_80",
                        "position": [421, 803],
                        "facing": "right",
                        "hp": 80,
                        "dashCooldown": 0,
                        "immunityTurns": 0,
                        "seenBy": ["m1", "m2"],
                    }
                ],
            }
        )
        cmd_clean = BotStrategy(explicit_center=(411, 411)).decide(s_no_armor)
        dashes_clean = [c for c in cmd_clean.mice if c.target == "e_80"]
        self.assertEqual(len(dashes_clean), 2)

        # 3) With armor=1 on 100-HP target, 2 attackers (50 + 30 = 50 post-armor) must NOT waste dashes!
        s_arm_2 = PlayerResponse.model_validate(
            {
                "roundId": "r-bs-arm2",
                "turnNo": 22,
                "size": [823, 823],
                "cells": cells,
                "mice": [
                    {"id": "m1", "position": [416, 803], "facing": "right", "hp": 100, "dashCooldown": 0},
                    {"id": "m2", "position": [421, 801], "facing": "down", "hp": 100, "dashCooldown": 0},
                ],
                "enemy": [
                    {
                        "id": "e_arm100",
                        "position": [421, 803],
                        "facing": "right",
                        "hp": 100,
                        "equipment": {"armor": 1},
                        "dashCooldown": 1,
                        "immunityTurns": 0,
                        "seenBy": ["m1", "m2"],
                    }
                ],
            }
        )
        cmd_arm2 = BotStrategy(explicit_center=(411, 411)).decide(s_arm_2)
        self.assertEqual(len([c for c in cmd_arm2.mice if c.target == "e_arm100"]), 0)

        # 4) 3 attackers vs armor=1, hp=80 (30 strips armor + 50 + 30 = 80 kill) & 4 attackers vs armor=1, hp=100 -> kill!
        s_arm_3 = PlayerResponse.model_validate(
            {
                "roundId": "r-bs-arm3",
                "turnNo": 23,
                "size": [823, 823],
                "cells": cells,
                "mice": [
                    {"id": "m1", "position": [416, 803], "facing": "right", "hp": 100, "dashCooldown": 0},
                    {"id": "m2", "position": [421, 801], "facing": "down", "hp": 100, "dashCooldown": 0},
                    {"id": "m3", "position": [421, 805], "facing": "up", "hp": 100, "dashCooldown": 0},
                ],
                "enemy": [
                    {
                        "id": "e_arm80",
                        "position": [421, 803],
                        "facing": "right",
                        "hp": 80,
                        "equipment": {"armor": 1},
                        "dashCooldown": 0,
                        "immunityTurns": 0,
                        "seenBy": ["m1", "m2", "m3"],
                    }
                ],
            }
        )
        cmd_arm3 = BotStrategy(explicit_center=(411, 411)).decide(s_arm_3)
        dashes_arm3 = [c for c in cmd_arm3.mice if c.target == "e_arm80"]
        self.assertEqual(len(dashes_arm3), 3)

        s_arm_4 = PlayerResponse.model_validate(
            {
                "roundId": "r-bs-arm4",
                "turnNo": 24,
                "size": [823, 823],
                "cells": cells,
                "mice": [
                    {"id": "m1", "position": [416, 803], "facing": "right", "hp": 100, "dashCooldown": 0},
                    {"id": "m2", "position": [421, 801], "facing": "down", "hp": 100, "dashCooldown": 0},
                    {"id": "m3", "position": [421, 805], "facing": "up", "hp": 100, "dashCooldown": 0},
                    {"id": "m4", "position": [425, 803], "facing": "left", "hp": 100, "dashCooldown": 0},
                ],
                "enemy": [
                    {
                        "id": "e_arm100",
                        "position": [421, 803],
                        "facing": "right",
                        "hp": 100,
                        "equipment": {"armor": 1},
                        "dashCooldown": 0,
                        "immunityTurns": 0,
                        "seenBy": ["m1", "m2", "m3", "m4"],
                    }
                ],
            }
        )
        cmd_arm4 = BotStrategy(explicit_center=(411, 411)).decide(s_arm_4)
        dashes_arm4 = [c for c in cmd_arm4.mice if c.target == "e_arm100"]
        self.assertEqual(len(dashes_arm4), 4)
        stop4 = [tuple(c.path[-2]) for c in dashes_arm4 if c.path]
        self.assertEqual(len(stop4), len(set(stop4)))

    def test_heal_and_defensive_facing_in_phase3(self) -> None:
        cells = [[x, 803] for x in range(410, 430)] + [[x, 804] for x in range(410, 430)]
        # 1) Mouse with hp=50, cheese=1 under enemy dash threat chooses {"heal": 1}
        s_heal = PlayerResponse.model_validate(
            {
                "roundId": "r-p3-heal",
                "turnNo": 20,
                "size": [823, 823],
                "cells": cells,
                "mice": [
                    {
                        "id": "m1",
                        "position": [420, 803],
                        "facing": "right",
                        "hp": 50,
                        "dashCooldown": 0,
                        "pocket": {"cheese": 1, "coins": 0},
                    }
                ],
                "enemy": [
                    {
                        "id": "e1",
                        "position": [415, 803],
                        "facing": "right",
                        "hp": 100,
                        "dashCooldown": 0,
                        "immunityTurns": 0,
                        "seenBy": ["m1"],
                    }
                ],
            }
        )
        cmd_h = BotStrategy(explicit_center=(411, 411)).decide(s_heal)
        self.assertEqual(cmd_h.mice[0].heal, 1)
        self.assertIsNone(cmd_h.mice[0].path)
        self.assertIsNone(cmd_h.mice[0].facing)

        # 2) Mouse with hp=50, cheese=0, dashCooldown=2 threatened by 50-HP lethal backstab turns facing="left" (takes 20 HP and survives!)
        s_turn = PlayerResponse.model_validate(
            {
                "roundId": "r-p3-turn",
                "turnNo": 21,
                "size": [823, 823],
                "cells": cells,
                "mice": [
                    {
                        "id": "m1",
                        "position": [420, 803],
                        "facing": "right",
                        "hp": 50,
                        "dashCooldown": 2,
                        "pocket": {"cheese": 0, "coins": 0},
                    }
                ],
                "enemy": [
                    {
                        "id": "e1",
                        "position": [415, 803],
                        "facing": "right",
                        "hp": 100,
                        "dashCooldown": 0,
                        "immunityTurns": 0,
                    }
                ],
            }
        )
        cmd_t = BotStrategy(explicit_center=(411, 411)).decide(s_turn)
        self.assertEqual(cmd_t.mice[0].facing, "left")
        self.assertIsNone(cmd_t.mice[0].path)

    def test_backstab_setup_aligns_end_facing_and_invalid_log_fetch(self) -> None:
        cells = [[x, y] for x in range(410, 435) for y in range(801, 806)]
        strategy = BotStrategy(explicit_center=(411, 411))
        # m1 at [415, 804] facing left, dashCooldown=1; enemy e1 at [422, 803] facing right.
        # Backstab setup should position behind e1 and make LAST step move right so m1 ends facing "right"!
        s = PlayerResponse.model_validate(
            {
                "roundId": "r-setup",
                "turnNo": 15,
                "size": [823, 823],
                "cells": cells,
                "mice": [
                    {"id": "m1", "position": [415, 804], "facing": "left", "speed": 5, "hp": 100, "dashCooldown": 1}
                ],
                "enemy": [
                    {
                        "id": "e1",
                        "position": [422, 803],
                        "facing": "right",
                        "hp": 50,
                        "dashCooldown": 1,
                        "immunityTurns": 0,
                        "seenBy": ["m1"],
                        "walked": [[420, 803], [421, 803], [422, 803]],
                    }
                ],
            }
        )
        cmd = strategy.decide(s)
        path = cmd.mice[0].path
        self.assertIsNotNone(path)
        assert path is not None
        self.assertGreaterEqual(len(path), 2)
        last_dx = path[-1][0] - path[-2][0]
        last_dy = path[-1][1] - path[-2][1]
        self.assertEqual((last_dx, last_dy), (1, 0), f"Expected final step right for 50-HP backstab setup, got {path}")

        # Verify /api/logs is called when moves[] reports reason='invalid' (using mock httpx transport)
        import httpx, tempfile

        calls: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            calls.append(f"{request.method} {request.url.path}")
            if request.url.path == "/api/arena":
                return httpx.Response(
                    200,
                    json={
                        "roundId": "r-inv",
                        "turnNo": 5,
                        "nextTurnIn": 1.4,
                        "cells": [[10, 10], [11, 10]],
                        "mice": [{"id": "m1", "position": [10, 10], "speed": 5}],
                        "moves": [{"mouseId": "m1", "action": "dash", "reason": "invalid", "requested": 3, "steps": 0}],
                    },
                )
            if request.url.path == "/api/move":
                return httpx.Response(200, json={"code": 0, "errors": []})
            if request.url.path == "/api/logs":
                return httpx.Response(200, json=[{"time": "2026-12-12T10:00:00Z", "message": "bad dash test"}])
            if request.url.path == "/api/rounds":
                return httpx.Response(200, json={"eventId": "e1", "now": "2026-12-12T10:00:00Z", "rounds": []})
            return httpx.Response(404)

        with tempfile.TemporaryDirectory() as tmp:
            settings = Settings(token="t", base_url="http://localhost", log_dir=Path(tmp))
            client = GameApiClient("http://localhost", "t", transport=httpx.MockTransport(handler))
            runner = BotRunner(settings, client=client)
            runner.run_once()
        self.assertIn("GET /api/logs", calls)

    def test_benchmark_150_turns_10_mice_15_enemies_finals(self) -> None:
        strategy = BotStrategy()
        cx, cy = 411, 411
        ring_cells = self._build_outer_ring_cells(cx, cy)
        ring_list = sorted(c for c in ring_cells if abs(math.hypot(c[0] - cx, c[1] - cy) - 393.0) <= 1.2)
        ring_list.sort(key=lambda c: math.atan2(c[1] - cy, c[0] - cx))

        mice_pos = [
            [18, 411], [18, 412], [19, 411], [19, 412], [20, 411],
            [20, 412], [21, 411], [21, 412], [19, 410], [20, 410],
        ]
        timings_ms: list[float] = []

        for t in range(1, 151):
            vis_cells = {c for mx, my in mice_pos for c in ring_cells if abs(c[0] - mx) <= 10 and abs(c[1] - my) <= 10}
            base_idx = (t * 2) % len(ring_list)
            enemies_payload = []
            for k in range(15):
                ep = ring_list[(base_idx + k * 5) % len(ring_list)]
                enemies_payload.append(
                    {
                        "id": f"e{k}",
                        "teamId": f"team{k % 4}",
                        "position": [ep[0], ep[1]],
                        "facing": ("down", "right", "up", "left")[k % 4],
                        "hp": 100 if k % 3 != 0 else 45,
                        "dashCooldown": k % 4,
                        "immunityTurns": 0,
                        "equipment": {"armor": 1 if k % 5 == 0 else 0},
                        "seenBy": [f"m{i}" for i in range(10)],
                        "walked": [[ep[0], ep[1]]],
                    }
                )
            mice_payload = [
                {
                    "id": f"m{i}",
                    "position": mice_pos[i],
                    "facing": ("down", "right", "up", "left")[i % 4],
                    "speed": 7 if i < 2 else 5,
                    "hp": 100 if i != 4 else 50,
                    "dashCooldown": 0 if i % 2 == 0 else 1,
                    "equipment": {"boots": 1} if i < 2 else {},
                    "pocket": {"cheese": 1, "coins": 0},
                }
                for i in range(10)
            ]
            state = PlayerResponse.model_validate(
                {
                    "roundId": "r-finals-10",
                    "turnNo": t,
                    "nextTurnIn": 1.48,
                    "size": [823, 823],
                    "cells": [[x, y] for x, y in vis_cells],
                    "cheese": [[mice_pos[0][0] + 1, mice_pos[0][1]]],
                    "mice": mice_payload,
                    "enemy": enemies_payload,
                }
            )
            t0 = time.perf_counter()
            cmd = strategy.decide(state)
            timings_ms.append((time.perf_counter() - t0) * 1000.0)

            # Verify zero invalid commands in all 150 turns for all 10 mice
            m_by_id = {m.id: m for m in state.mice}
            e_by_id = {e.id: e for e in state.enemy}
            stop_seen: set[tuple[int, int]] = set()
            end_seen: set[tuple[int, int]] = set()
            self.assertEqual(len(cmd.mice), 10)
            for cm in cmd.mice:
                m_obj = m_by_id[cm.id]
                if cm.target is not None:
                    self.assertIsNone(cm.heal)
                    self.assertIsNone(cm.facing)
                    self.assertIsNotNone(cm.path)
                    assert cm.path is not None
                    e_obj = e_by_id[cm.target]
                    self.assertIn(cm.id, e_obj.seenBy)
                    self.assertEqual(e_obj.immunityTurns, 0)
                    self.assertEqual(tuple(cm.path[-1]), e_obj.pos)
                    prev_step = tuple(cm.path[-2]) if len(cm.path) >= 2 else m_obj.pos
                    self.assertEqual(
                        (cm.path[-1][0] - prev_step[0], cm.path[-1][1] - prev_step[1]),
                        dir_vec(m_obj.facing, strategy.world.y_up_sign),
                    )
                    max_r = m_obj.boosted_dash_range if cm.boost else m_obj.dash_range
                    self.assertLessEqual(len(cm.path) - 1, max_r)
                    self.assertNotIn(prev_step, stop_seen)
                    stop_seen.add(prev_step)
                elif cm.path is not None:
                    self.assertLessEqual(len(cm.path), m_obj.speed)
                    end_c = tuple(cm.path[-1])
                    self.assertNotIn(end_c, end_seen)
                    end_seen.add(end_c)

            by_cmd = {c.id: c for c in cmd.mice}
            for i in range(10):
                cm = by_cmd[f"m{i}"]
                if cm.target is None and cm.path:
                    for stp in cm.path:
                        sc = (stp[0], stp[1])
                        if sc in ring_cells:
                            mice_pos[i] = [sc[0], sc[1]]
                        else:
                            break

        # Also verify PDF ball speed=4 is inferred accurately across 2 turns
        w4 = WorldMemory()
        w4.update(
            PlayerResponse.model_validate(
                {
                    "roundId": "r-b4",
                    "turnNo": 10,
                    "cells": [[x, 10] for x in range(10, 30)],
                    "mice": [{"id": "m1", "position": [10, 10]}],
                    "traps": [{"type": "ball", "position": [12, 10], "facing": "right", "active": True}],
                }
            )
        )
        w4.update(
            PlayerResponse.model_validate(
                {
                    "roundId": "r-b4",
                    "turnNo": 11,
                    "cells": [[x, 10] for x in range(10, 30)],
                    "mice": [{"id": "m1", "position": [10, 10]}],
                    "traps": [{"type": "ball", "position": [16, 10], "facing": "right", "active": True}],
                }
            )
        )
        self.assertEqual(len(w4.tracked_balls), 1)
        self.assertTrue(w4.tracked_balls[0].speed_known)
        self.assertEqual(w4.tracked_balls[0].speed, 4)

        avg_ms = sum(timings_ms) / len(timings_ms)
        max_ms = max(timings_ms)
        self.assertLess(avg_ms, 40.0, f"10-mouse average decide() too slow: {avg_ms:.2f}ms")
        self.assertLess(max_ms, 60.0, f"10-mouse max decide() exceeded 60ms cap: {max_ms:.2f}ms")

    def test_stop_cell_conflict_forbidden_same_side(self) -> None:
        cells = [[x, y] for x in range(410, 440) for y in range(801, 806)]
        # 3 mice all facing 'left' behind 100-HP enemy facing 'left' -> NEVER send 2-3 mice to same stop_cell!
        s = PlayerResponse.model_validate(
            {
                "roundId": "r-no-collide-stop",
                "turnNo": 20,
                "size": [823, 823],
                "cells": cells,
                "mice": [
                    {"id": "m1", "position": [425, 803], "facing": "left", "hp": 100, "dashCooldown": 0},
                    {"id": "m2", "position": [426, 802], "facing": "left", "hp": 100, "dashCooldown": 0},
                    {"id": "m3", "position": [427, 804], "facing": "left", "hp": 100, "dashCooldown": 0},
                ],
                "enemy": [
                    {
                        "id": "e_same",
                        "position": [421, 803],
                        "facing": "left",
                        "hp": 100,
                        "dashCooldown": 0,
                        "immunityTurns": 0,
                        "seenBy": ["m1", "m2", "m3"],
                    }
                ],
            }
        )
        cmd = BotStrategy(explicit_center=(411, 411)).decide(s)
        dashes = [c for c in cmd.mice if c.target == "e_same"]
        stop_cells = [tuple(c.path[-2]) for c in dashes if c.path and len(c.path) >= 2]
        self.assertLessEqual(len(dashes), 1)
        self.assertEqual(len(stop_cells), len(set(stop_cells)))

    def test_instant_3side_oneshot_110_hp(self) -> None:
        cells = [[x, y] for x in range(410, 440) for y in range(800, 807)]
        # 3 mice with facing = left (50), up (30), down (30) within 8 cells of 100-HP enemy facing left
        s = PlayerResponse.model_validate(
            {
                "roundId": "r-3side-110",
                "turnNo": 25,
                "size": [823, 823],
                "cells": cells,
                "mice": [
                    {"id": "m_back", "position": [426, 803], "facing": "left", "hp": 100, "dashCooldown": 0},
                    {"id": "m_bot", "position": [421, 806], "facing": "up", "hp": 100, "dashCooldown": 0},
                    {"id": "m_top", "position": [421, 800], "facing": "down", "hp": 100, "dashCooldown": 0},
                ],
                "enemy": [
                    {
                        "id": "e_100",
                        "position": [421, 803],
                        "facing": "left",
                        "hp": 100,
                        "dashCooldown": 0,
                        "immunityTurns": 0,
                        "seenBy": ["m_back", "m_bot", "m_top"],
                    }
                ],
            }
        )
        cmd = BotStrategy(explicit_center=(411, 411)).decide(s)
        dashes = [c for c in cmd.mice if c.target == "e_100"]
        self.assertEqual(len(dashes), 3)
        stop_cells = {tuple(c.path[-2]) for c in dashes if c.path and len(c.path) >= 2}
        self.assertEqual(stop_cells, {(422, 803), (421, 804), (421, 802)})

    def test_compass_formation_5_and_10_mice(self) -> None:
        # 5-wide horizontal ring strip around bottom [395..465, 801..805] (center=(411, 411), r ~ 392)
        cells = [[x, y] for x in range(395, 466) for y in range(801, 806)]
        walls = [[x, 800] for x in range(395, 466)] + [[x, 806] for x in range(395, 466)]

        for squad_size in (5, 10):
            strat = BotStrategy(explicit_center=(411, 411))
            mice_payload = [
                {
                    "id": f"c_{i:02d}",
                    "position": [428 + (i // 5) * 2, 801 + (i % 5)],
                    "facing": "right",
                    "speed": 5,
                    "hp": 100,
                }
                for i in range(squad_size)
            ]

            state = PlayerResponse.model_validate(
                {
                    "roundId": f"r-compass-{squad_size}",
                    "turnNo": 20,
                    "size": [823, 823],
                    "cells": cells,
                    "walls": walls,
                    "mice": mice_payload,
                }
            )
            cmd = strat.decide(state)
            tan_dir, inw_dir, out_dir = strat._local_compass_axes((428, 803), (411, 411))
            end_facings: set[str] = set()
            for cm in cmd.mice:
                self.assertTrue(cm.path)
                assert cm.path is not None
                prev = next(mp["position"] for mp in mice_payload if mp["id"] == cm.id)
                if len(cm.path) >= 2:
                    prev = cm.path[-2]
                dx = cm.path[-1][0] - prev[0]
                dy = cm.path[-1][1] - prev[1]
                f_step = (
                    "right" if dx == 1 else "left" if dx == -1 else ("up" if dy == -1 else "down")
                )
                end_facings.add(f_step)
            self.assertEqual(
                end_facings,
                {tan_dir, inw_dir, out_dir},
                f"Expected all 3 Compass facings ({tan_dir}, {inw_dir}, {out_dir}) for squad_size={squad_size}, got {end_facings}",
            )

    def test_encircle_1turn_setup_and_next_turn_oneshot(self) -> None:
        cells = [[x, y] for x in range(410, 445) for y in range(800, 807)]
        strat = BotStrategy(explicit_center=(411, 411))
        # Enemy at [431, 803] facing left, walking left -> pred_pos ~ [427, 803].
        # 4 mice start ~9-11 cells away (no immediate dash lethal), positioned so 1 turn puts them into
        # back ('left'), side_1 ('up'), side_2 ('down'), front ('right') around [427, 803] (or [426, 803]).
        mice = [
            {"id": "w_front", "position": [420, 803], "facing": "up", "speed": 5, "hp": 100, "dashCooldown": 0},
            {"id": "w_bot", "position": [422, 805], "facing": "right", "speed": 5, "hp": 100, "dashCooldown": 0},
            {"id": "w_top", "position": [422, 801], "facing": "right", "speed": 5, "hp": 100, "dashCooldown": 0},
            {"id": "w_back", "position": [430, 802], "facing": "down", "speed": 5, "hp": 100, "dashCooldown": 0},
        ]
        s_turn1 = PlayerResponse.model_validate(
            {
                "roundId": "r-encircle",
                "turnNo": 20,
                "size": [823, 823],
                "cells": cells,
                "mice": mice,
                "enemy": [
                    {
                        "id": "e_prey",
                        "position": [431, 803],
                        "facing": "left",
                        "hp": 100,
                        "dashCooldown": 1,
                        "immunityTurns": 0,
                        "seenBy": [],
                        "walked": [[435, 803], [434, 803], [433, 803], [432, 803], [431, 803]],
                    }
                ],
            }
        )
        cmd1 = strat.decide(s_turn1)
        by_id1 = {c.id: c for c in cmd1.mice}
        # Advance mice on Turn 1 and update their final facings from path/turn
        new_mice = []
        chosen_facings = set()
        for mp in mice:
            cm = by_id1[mp["id"]]
            self.assertIsNone(cm.target, f"Mouse {mp['id']} wasted non-lethal dash on turn 1!")
            pos = list(mp["position"])
            fac = mp["facing"]
            if cm.facing:
                fac = cm.facing
            elif cm.path:
                prev = pos if len(cm.path) == 1 else cm.path[-2]
                pos = list(cm.path[-1])
                dx, dy = pos[0] - prev[0], pos[1] - prev[1]
                if dx == 1:
                    fac = "right"
                elif dx == -1:
                    fac = "left"
                elif dy == -1:
                    fac = "up"
                elif dy == 1:
                    fac = "down"
            chosen_facings.add(fac)
            new_mice.append(
                {"id": mp["id"], "position": pos, "facing": fac, "speed": 5, "hp": 100, "dashCooldown": 0}
            )
        # All 4 distinct surround directions achieved in 1 turn!
        self.assertGreaterEqual(len(chosen_facings), 3)

        # Turn 2: Enemy walked 4 steps left to predicted [427, 803] (or [426, 803]); now mice see it & synchronously 1-shot kill!
        pred_enemy = [427, 803]
        s_turn2 = PlayerResponse.model_validate(
            {
                "roundId": "r-encircle",
                "turnNo": 21,
                "size": [823, 823],
                "cells": cells,
                "mice": new_mice,
                "enemy": [
                    {
                        "id": "e_prey",
                        "position": pred_enemy,
                        "facing": "left",
                        "hp": 100,
                        "dashCooldown": 0,
                        "immunityTurns": 0,
                        "seenBy": [m["id"] for m in new_mice],
                        "walked": [[431, 803], [430, 803], [429, 803], [428, 803], pred_enemy],
                    }
                ],
            }
        )
        cmd2 = strat.decide(s_turn2)
        dashes2 = [c for c in cmd2.mice if c.target == "e_prey"]
        self.assertGreaterEqual(len(dashes2), 3)
        stop_cells2 = [tuple(c.path[-2]) if c.path and len(c.path) >= 2 else tuple(next(m["position"] for m in new_mice if m["id"] == c.id)) for c in dashes2]
        self.assertEqual(len(stop_cells2), len(set(stop_cells2)))
        total_exec_dmg = 0
        fac_map = {m["id"]: m["facing"] for m in new_mice}
        for c in dashes2:
            f = fac_map[c.id]
            total_exec_dmg += 50 if f == "left" else (20 if f == "right" else 30)
        self.assertGreaterEqual(total_exec_dmg, 100)


class TestWolfpackRefinements(unittest.TestCase):
    def test_phase4_stop_cell_blocks_non_dashing_ally_and_cd_enemy(self) -> None:
        cells = [[x, y] for x in range(415, 435) for y in range(801, 806)]
        # m_blocker has dashCooldown=1 on (424, 803) which is stop_cell for m_dash facing right into e1 (425, 803)
        strat = BotStrategy(explicit_center=(411, 411))
        s = PlayerResponse.model_validate(
            {
                "roundId": "r-p4-ally-block",
                "turnNo": 20,
                "size": [823, 823],
                "cells": cells,
                "mice": [
                    {"id": "m_dash", "position": [420, 803], "facing": "right", "hp": 100, "dashCooldown": 0},
                    {"id": "m_blocker", "position": [424, 803], "facing": "right", "hp": 100, "dashCooldown": 1},
                ],
                "enemy": [
                    {"id": "e1", "position": [425, 803], "facing": "right", "hp": 30, "dashCooldown": 1, "seenBy": ["m_dash", "m_blocker"]}
                ],
            }
        )
        cmd = strat.decide(s)
        by_id = {c.id: c for c in cmd.mice}
        self.assertIsNone(by_id["m_dash"].target)

        # Enemy on stop_cell with dashCooldown > 0 also blocks dash onto its cell
        s_eblock = PlayerResponse.model_validate(
            {
                "roundId": "r-p4-eblock",
                "turnNo": 20,
                "size": [823, 823],
                "cells": cells,
                "mice": [{"id": "m_dash", "position": [420, 803], "facing": "right", "hp": 100, "dashCooldown": 0}],
                "enemy": [
                    {"id": "e_guard", "position": [424, 803], "facing": "left", "hp": 100, "dashCooldown": 2, "seenBy": ["m_dash"]},
                    {"id": "e_target", "position": [425, 803], "facing": "right", "hp": 20, "dashCooldown": 1, "seenBy": ["m_dash"]},
                ],
            }
        )
        cmd_eb = BotStrategy(explicit_center=(411, 411)).decide(s_eblock)
        self.assertIsNone(cmd_eb.mice[0].target)

    def test_strict_lethality_no_overkill_headon20_opposite_sides_and_cd_priority(self) -> None:
        cells = [[x, y] for x in range(415, 435) for y in range(800, 807)]
        # 1) 2 mice (50+30=80) into 100-HP enemy -> forbidden!
        s_nonlethal = PlayerResponse.model_validate(
            {
                "roundId": "r-nonlethal",
                "turnNo": 20,
                "size": [823, 823],
                "cells": cells,
                "mice": [
                    {"id": "m_back", "position": [417, 803], "facing": "right", "hp": 100, "dashCooldown": 0},
                    {"id": "m_side", "position": [421, 801], "facing": "down", "hp": 100, "dashCooldown": 0},
                ],
                "enemy": [
                    {"id": "e100", "position": [421, 803], "facing": "right", "hp": 100, "dashCooldown": 1, "seenBy": ["m_back", "m_side"]}
                ],
            }
        )
        cmd_nl = BotStrategy(explicit_center=(411, 411)).decide(s_nonlethal)
        self.assertTrue(all(c.target is None for c in cmd_nl.mice))

        # 2) Head-on 20 dmg vs 20 HP enemy (>= allows finishing)
        s_head20 = PlayerResponse.model_validate(
            {
                "roundId": "r-head20",
                "turnNo": 20,
                "size": [823, 823],
                "cells": cells,
                "mice": [{"id": "m1", "position": [418, 803], "facing": "right", "hp": 100, "dashCooldown": 0}],
                "enemy": [{"id": "e20", "position": [421, 803], "facing": "left", "hp": 20, "dashCooldown": 1, "seenBy": ["m1"]}],
            }
        )
        cmd_h20 = BotStrategy(explicit_center=(411, 411)).decide(s_head20)
        self.assertEqual(cmd_h20.mice[0].target, "e20")

        # 3) Anti-overkill: 3 mice reachable vs 50 HP enemy (+ nearby 3rd party) -> ONLY 1 mouse (50 dmg) dashes!
        s_okill = PlayerResponse.model_validate(
            {
                "roundId": "r-no-okill",
                "turnNo": 20,
                "size": [823, 823],
                "cells": cells,
                "mice": [
                    {"id": "m_back", "position": [417, 803], "facing": "right", "hp": 100, "dashCooldown": 0},
                    {"id": "m_s1", "position": [421, 801], "facing": "down", "hp": 100, "dashCooldown": 0},
                    {"id": "m_s2", "position": [421, 805], "facing": "up", "hp": 100, "dashCooldown": 0},
                ],
                "enemy": [
                    {"id": "e50", "teamId": "tA", "position": [421, 803], "facing": "right", "hp": 50, "dashCooldown": 1, "seenBy": ["m_back", "m_s1", "m_s2"]},
                    {"id": "e_third", "teamId": "tB", "position": [427, 803], "facing": "left", "hp": 100, "dashCooldown": 0, "seenBy": []},
                ],
            }
        )
        cmd_ok = BotStrategy(explicit_center=(411, 411)).decide(s_okill)
        dashes_ok = [c for c in cmd_ok.mice if c.target == "e50"]
        self.assertEqual(len(dashes_ok), 1)
        self.assertEqual(dashes_ok[0].id, "m_back")

        # 4) 2-mouse kill vs 60 HP prefers opposite pair (back+front: >=60 even if enemy turns) over back+side (min 50 if turns)
        s_opp = PlayerResponse.model_validate(
            {
                "roundId": "r-opp",
                "turnNo": 20,
                "size": [823, 823],
                "cells": cells,
                "mice": [
                    {"id": "m_back", "position": [417, 803], "facing": "right", "hp": 100, "dashCooldown": 0},
                    {"id": "m_side", "position": [421, 801], "facing": "down", "hp": 100, "dashCooldown": 0},
                    {"id": "m_front", "position": [425, 803], "facing": "left", "hp": 100, "dashCooldown": 0},
                ],
                "enemy": [
                    {"id": "e60", "position": [421, 803], "facing": "right", "hp": 60, "dashCooldown": 1, "seenBy": ["m_back", "m_side", "m_front"]}
                ],
            }
        )
        cmd_opp = BotStrategy(explicit_center=(411, 411)).decide(s_opp)
        opp_ids = {c.id for c in cmd_opp.mice if c.target == "e60"}
        self.assertEqual(opp_ids, {"m_back", "m_front"})

        # 5) Prefer target with dashCooldown > 0 over dashCooldown == 0
        s_cd = PlayerResponse.model_validate(
            {
                "roundId": "r-cd-prio",
                "turnNo": 20,
                "size": [823, 823],
                "cells": cells,
                "mice": [{"id": "m1", "position": [420, 803], "facing": "right", "hp": 100, "dashCooldown": 0}],
                "enemy": [
                    {"id": "e_cd0", "position": [424, 802], "facing": "right", "hp": 40, "dashCooldown": 0, "seenBy": ["m1"]},
                    {"id": "e_cd2", "position": [424, 804], "facing": "right", "hp": 45, "dashCooldown": 2, "seenBy": ["m1"]},
                ],
            }
        )
        cmd_cd = BotStrategy(explicit_center=(411, 411)).decide(s_cd)
        self.assertEqual(cmd_cd.mice[0].target, "e_cd2")

    def test_cheese_boost_reserve_and_phase3_4_rescue_priority(self) -> None:
        cells = [[x, y] for x in range(410, 440) for y in range(801, 806)]
        # Cheese == 1 even at hp=100 must NOT boost dash (needs 10 steps for stop_cell [424,803] from [415,803] = 9)
        s_c1 = PlayerResponse.model_validate(
            {
                "roundId": "r-c1",
                "turnNo": 20,
                "size": [823, 823],
                "cells": cells,
                "mice": [{"id": "m1", "position": [415, 803], "facing": "right", "hp": 100, "pocket": {"cheese": 1}}],
                "enemy": [{"id": "e1", "position": [425, 803], "facing": "right", "hp": 30, "dashCooldown": 1, "seenBy": ["m1"]}],
            }
        )
        cmd_c1 = BotStrategy(explicit_center=(411, 411)).decide(s_c1)
        self.assertIsNone(cmd_c1.mice[0].boost)
        self.assertIsNone(cmd_c1.mice[0].target)

        # Cheese == 2 allows boost=True
        s_c2 = PlayerResponse.model_validate(
            {
                "roundId": "r-c2",
                "turnNo": 20,
                "size": [823, 823],
                "cells": cells,
                "mice": [{"id": "m1", "position": [415, 803], "facing": "right", "hp": 100, "pocket": {"cheese": 2}}],
                "enemy": [{"id": "e1", "position": [425, 803], "facing": "right", "hp": 30, "dashCooldown": 1, "seenBy": ["m1"]}],
            }
        )
        cmd_c2 = BotStrategy(explicit_center=(411, 411)).decide(s_c2)
        self.assertEqual(cmd_c2.mice[0].target, "e1")
        self.assertTrue(cmd_c2.mice[0].boost)

        # Phase 3 rescue on hp=65 (<=70) under 50-HP threat with dashCooldown==0 turns facing
        s_turn65 = PlayerResponse.model_validate(
            {
                "roundId": "r-p3-65",
                "turnNo": 20,
                "size": [823, 823],
                "cells": cells,
                "mice": [{"id": "m1", "position": [420, 803], "facing": "right", "hp": 65, "dashCooldown": 0}],
                "enemy": [{"id": "e1", "position": [415, 803], "facing": "right", "hp": 100, "dashCooldown": 0}],
            }
        )
        cmd_t65 = BotStrategy(explicit_center=(411, 411)).decide(s_turn65)
        self.assertEqual(cmd_t65.mice[0].facing, "left")

        # Phase 4 emergency dodge dash when turning cannot save (hp=20 vs e1 facing left) and e_escape is in range
        s_dodge = PlayerResponse.model_validate(
            {
                "roundId": "r-p4-dodge",
                "turnNo": 20,
                "size": [823, 823],
                "cells": cells,
                "mice": [{"id": "m1", "position": [420, 803], "facing": "right", "hp": 20, "dashCooldown": 0}],
                "enemy": [
                    {"id": "e_killer", "position": [424, 803], "facing": "left", "hp": 100, "dashCooldown": 0, "seenBy": ["m1"]},
                    {"id": "e_escape", "position": [424, 805], "facing": "right", "hp": 100, "dashCooldown": 1, "seenBy": ["m1"]},
                ],
            }
        )
        cmd_dodge = BotStrategy(explicit_center=(411, 411)).decide(s_dodge)
        self.assertIsNotNone(cmd_dodge.mice[0].target)

    def test_kite_one_turn_ahead_cd1_and_boots(self) -> None:
        cells = [[x, 803] for x in range(410, 445)]
        # Wounded mouse hp=45 at [425, 803] vs enemy with boots=1, dashCooldown=1 at [435, 803] (dist=10 <= 10!)
        # Must kite strictly > 10 (to <= 424)
        s = PlayerResponse.model_validate(
            {
                "roundId": "r-kite-cd1",
                "turnNo": 20,
                "size": [823, 823],
                "cells": cells,
                "mice": [{"id": "m1", "position": [425, 803], "facing": "left", "hp": 45, "dashCooldown": 0, "speed": 5}],
                "enemy": [
                    {"id": "e1", "position": [435, 803], "facing": "left", "hp": 100, "dashCooldown": 1, "equipment": {"boots": 1}}
                ],
            }
        )
        cmd = BotStrategy(explicit_center=(411, 411)).decide(s)
        self.assertTrue(cmd.mice[0].path)
        assert cmd.mice[0].path is not None
        end_x = cmd.mice[0].path[-1][0]
        self.assertGreater(abs(435 - end_x), 10)

    def test_enemy_spawn_preban_immunity4_and_no_dash_through(self) -> None:
        cells = [[x, y] for x in range(410, 435) for y in range(801, 806)]
        strat = BotStrategy(explicit_center=(411, 411))
        s = PlayerResponse.model_validate(
            {
                "roundId": "r-ban-imm4",
                "turnNo": 20,
                "size": [823, 823],
                "cells": cells,
                "mice": [{"id": "m1", "position": [415, 803], "facing": "right", "hp": 100, "dashCooldown": 0}],
                "enemy": [
                    {
                        "id": "e_spawn",
                        "position": [422, 803],
                        "facing": "right",
                        "hp": 100,
                        "immunityTurns": 4,
                        "walked": [[419, 803], [420, 803], [421, 803], [422, 803]],
                    }
                ],
            }
        )
        strat.decide(s)
        self.assertIn((419, 803), strat.world.blocked_spawn_cells)
        self.assertIn((420, 803), strat.world.blocked_spawn_cells)
        self.assertIn((421, 803), strat.world.blocked_spawn_cells)
        self.assertNotIn((422, 803), strat.world.blocked_spawn_cells)

        # Verify dash path never goes through banned spawn cell (419,803) along corridor
        corridor = {(x, 803) for x in range(415, 425)}
        res = find_dash_path(
            start=(415, 803),
            target_pos=(423, 803),
            mouse_facing="right",
            max_steps_before_target=8,
            walkable=corridor,
            blocked=strat.world.blocked_spawn_cells,
            y_up_sign=-1,
        )
        self.assertIsNone(res)

    def test_pack_cohesion_stall_march_full_speed_gt14_and_wave_reset(self) -> None:
        # 1) Distance > 14: patrolling wolf takes full speed steps (5) without short 1-3 step jitter
        cells = [[x, y] for x in range(395, 460) for y in range(801, 806)]
        walls = [[x, 800] for x in range(395, 460)] + [[x, 806] for x in range(395, 460)]
        strat = BotStrategy(explicit_center=(411, 411))
        s_far = PlayerResponse.model_validate(
            {
                "roundId": "r-full-spd",
                "turnNo": 20,
                "size": [823, 823],
                "cells": cells,
                "walls": walls,
                "mice": [{"id": "m1", "position": [415, 803], "facing": "right", "speed": 5, "hp": 100}],
                "enemy": [{"id": "e_far", "position": [440, 803], "facing": "left", "hp": 100, "dashCooldown": 0}],
            }
        )
        cmd_far = strat.decide(s_far)
        self.assertEqual(len(cmd_far.mice[0].path or []), 5)

        # 2) Wave reset when prev_alive == 0 -> curr_alive > 0 even reusing same UUIDs
        strat.decide(PlayerResponse.model_validate({"roundId": "r-full-spd", "turnNo": 21, "size": [823, 823], "mice": []}))
        s_respawn = PlayerResponse.model_validate(
            {
                "roundId": "r-full-spd",
                "turnNo": 22,
                "size": [823, 823],
                "cells": cells,
                "mice": [{"id": "m1", "position": [418, 803], "facing": "right", "speed": 5, "hp": 100}],
            }
        )
        strat.decide(s_respawn)
        self.assertEqual(strat._crippled_turns, 0)
        self.assertEqual(strat.forced_march_until_turn, -1)

        # 3) Stall forced march: oscillate pack_center < 15 cells over 7 turns -> activates forced_march_until_turn
        strat_stall = BotStrategy(explicit_center=(411, 411))
        for t in range(1, 10):
            x_base = 420 if t % 2 == 0 else 422
            st = PlayerResponse.model_validate(
                {
                    "roundId": "r-stall",
                    "turnNo": t,
                    "size": [823, 823],
                    "cells": cells,
                    "mice": [
                        {"id": "m1", "position": [x_base, 803], "speed": 5, "hp": 100},
                        {"id": "m2", "position": [x_base + 1, 803], "speed": 5, "hp": 100},
                    ],
                }
            )
            strat_stall.decide(st)
        self.assertGreaterEqual(strat_stall.forced_march_until_turn, 8)

    def test_loot_recall_calibration_equip_trap5_no_trap_events(self) -> None:
        # 1) equip never serialized
        cm = CommandMouse(id="m1", equip=["boots"])
        self.assertNotIn("equip", cm.to_payload())

        # 2) Loot ignores belt/coins, stops strictly on cheese/bag <= 5 steps
        cells = [[x, y] for x in range(410, 435) for y in range(801, 806)]
        s_loot = PlayerResponse.model_validate(
            {
                "roundId": "r-loot-filter",
                "turnNo": 20,
                "size": [823, 823],
                "cells": cells,
                "coins": [[417, 803]],
                "bags": [{"position": [417, 802], "belt": 1}],
                "cheese": [[418, 803]],
                "mice": [{"id": "m1", "position": [415, 803], "facing": "right", "hp": 100, "speed": 5, "pocket": {"coins": 0, "cheese": 0}}],
            }
        )
        cmd_l = BotStrategy(explicit_center=(411, 411)).decide(s_loot)
        self.assertEqual(cmd_l.mice[0].path[-1], [418, 803])

        # 3) Recall calibration: 2 crippled mice (hp<=30, cheese==0, score=40<=50) recall after 2 turns, disabled if score > 50 / > 60
        strat_rec = BotStrategy(explicit_center=(411, 411))
        for t in (100, 101):
            sr = PlayerResponse.model_validate(
                {
                    "roundId": "r-rec-cal",
                    "turnNo": t,
                    "size": [823, 823],
                    "cells": [[20, 411], [21, 411]],
                    "mice": [
                        {"id": "m1", "position": [20, 411], "hp": 25, "pocket": {"cheese": 0}},
                        {"id": "m2", "position": [21, 411], "hp": 30, "pocket": {"cheese": 0}},
                    ],
                }
            )
            cmd_r = strat_rec.decide(sr, turns_remaining_hint=100)
            if t == 100:
                strat_rec.estimated_score = 40
        self.assertTrue(cmd_r.recall)

        strat_hi = BotStrategy(explicit_center=(411, 411))
        for t in (100, 101, 102):
            sr_hi = PlayerResponse.model_validate(
                {
                    "roundId": "r-rec-hi",
                    "turnNo": t,
                    "size": [823, 823],
                    "cells": [[20, 411], [21, 411]],
                    "mice": [{"id": "m1", "position": [20, 411], "hp": 25, "pocket": {"cheese": 0}}],
                }
            )
            cmd_hi = strat_hi.decide(sr_hi, turns_remaining_hint=100)
            if t == 100:
                strat_hi.estimated_score = 65
        self.assertFalse(bool(cmd_hi.recall))

        # 4) Without trapEvents: -75 HP ball classified as ball_hotspots (NOT hatch); hatch gets cooldown 5
        world = WorldMemory()
        world.update(
            PlayerResponse.model_validate(
                {
                    "roundId": "r-no-tev",
                    "turnNo": 10,
                    "cells": [[x, 10] for x in range(10, 20)],
                    "mice": [
                        {"id": "m1", "position": [10, 10], "hp": 100},
                        {"id": "m2", "position": [10, 10], "hp": 100},
                    ],
                }
            )
        )
        world.record_sent_commands({"m1": [(11, 10), (12, 10)], "m2": [(13, 10), (14, 10)]}, turn_no=10)
        world.update(
            PlayerResponse.model_validate(
                {
                    "roundId": "r-no-tev",
                    "turnNo": 11,
                    "cells": [[x, 10] for x in range(10, 20)],
                    "mice": [
                        {"id": "m1", "position": [12, 10], "hp": 25},
                        {"id": "m2", "position": [14, 10], "hp": 50},
                    ],
                    "moves": [
                        {"mouseId": "m1", "action": "move", "steps": 2, "reason": "trap", "position": [12, 10]},
                        {"mouseId": "m2", "action": "move", "steps": 2, "reason": "trap", "position": [14, 10]},
                    ],
                }
            )
        )
        self.assertIn((12, 10), world.ball_hotspots)
        self.assertNotIn((12, 10), world.known_traps)
        self.assertIn((14, 10), world.known_traps)
        self.assertEqual(world.hidden_traps[(14, 10)].reactivate_turn, 16)


class TestPatchCompatibility(unittest.TestCase):
    def test_patch_loot_2elem_null_trapevents_and_bag_no_loop(self) -> None:
        # 1) 2-element coins/cheese, null trapEvents, missing boots/armors, and mystery bag pickup (<=3 detour)
        cells = [[x, y] for x in range(415, 435) for y in range(801, 806)]
        strat = BotStrategy(explicit_center=(411, 411))
        s1 = PlayerResponse.model_validate(
            {
                "roundId": "r-patch-bag",
                "turnNo": 20,
                "size": [823, 823],
                "cells": cells,
                "coins": [[417, 804], [417, 804]],
                "cheese": [[419, 805]],
                "bags": [{"position": [421, 803]}],
                "trapEvents": None,
                "mice": [{"id": "m1", "position": [418, 803], "facing": "right", "speed": 5, "hp": 100}],
            }
        )
        self.assertEqual(s1.trapEvents, [])
        cmd1 = strat.decide(s1)
        self.assertEqual(strat.world.coins[(417, 804)], 2)
        self.assertEqual(strat.world.cheese[(419, 805)], 1)
        # Bag [421, 803] is 3 steps away -> mouse ends strictly on bag cell
        self.assertIsNotNone(cmd1.mice[0].path)
        self.assertEqual(cmd1.mice[0].path[-1], [421, 803])

        # 2) Anti-loop: mouse stood on bag [421, 803], bag stayed (only coins or already-owned slot) -> ignored next turn!
        s2 = PlayerResponse.model_validate(
            {
                "roundId": "r-patch-bag",
                "turnNo": 21,
                "size": [823, 823],
                "cells": cells,
                "bags": [{"position": [421, 803], "coins": 3}],
                "mice": [{"id": "m1", "position": [421, 803], "facing": "right", "speed": 5, "hp": 100}],
            }
        )
        cmd2 = strat.decide(s2)
        self.assertTrue(cmd2.mice[0].path)
        self.assertNotEqual(cmd2.mice[0].path[-1], [421, 803])

        # Turn 22: mouse moved away and bag appears as all-zeros from afar -> must NOT loop back onto checked bag!
        m1_next = cmd2.mice[0].path[-1]
        s3 = PlayerResponse.model_validate(
            {
                "roundId": "r-patch-bag",
                "turnNo": 22,
                "size": [823, 823],
                "cells": cells,
                "bags": [{"position": [421, 803]}],
                "mice": [{"id": "m1", "position": m1_next, "facing": "right", "speed": 5, "hp": 100}],
            }
        )
        cmd3 = strat.decide(s3)
        if cmd3.mice[0].path:
            self.assertNotEqual(cmd3.mice[0].path[-1], [421, 803])

    def test_patch_ball_speed6_segment_evasion_and_inactive_ignored(self) -> None:
        # Ball at [426, 803] facing left with active=False must still be treated as active speed=6!
        # Mouse at [421, 804] would cross row 803 if safe, so it must NOT step onto [420..426, 803] or intersect it.
        cells = [[x, y] for x in range(415, 435) for y in range(801, 806)]
        walls = [[428, 803]]
        strat = BotStrategy(explicit_center=(411, 411))
        s = PlayerResponse.model_validate(
            {
                "roundId": "r-ball6",
                "turnNo": 20,
                "size": [823, 823],
                "cells": cells,
                "walls": walls,
                "traps": [{"type": "ball", "position": [426, 803], "facing": "left", "active": False}],
                "mice": [{"id": "m1", "position": [421, 804], "facing": "up", "speed": 5, "hp": 100}],
            }
        )
        cmd = strat.decide(s)
        ball_seg = {(x, 803) for x in range(420, 427)}
        self.assertTrue(ball_seg.issubset(strat.world.ball_danger_cells))
        if cmd.mice[0].path:
            for step in cmd.mice[0].path:
                self.assertNotIn((step[0], step[1]), strat.world.ball_danger_cells)

    def test_patch_squad7_parallel_volleys_and_compass_formation(self) -> None:
        cells = [[x, y] for x in range(410, 455) for y in range(800, 807)]
        walls = [[x, 799] for x in range(410, 455)] + [[x, 807] for x in range(410, 455)]
        # 1) 7 mice: 3 oneshot e1 (hp=100), remaining 4 (including overflow/same-facing reserve!) oneshot e2 (hp=100)
        mice7 = [
            {"id": "m0", "position": [417, 803], "facing": "right", "hp": 100, "dashCooldown": 0},
            {"id": "m1", "position": [421, 801], "facing": "down", "hp": 100, "dashCooldown": 0},
            {"id": "m2", "position": [421, 805], "facing": "up", "hp": 100, "dashCooldown": 0},
            {"id": "m3", "position": [430, 803], "facing": "right", "hp": 100, "dashCooldown": 0},
            {"id": "m4", "position": [434, 801], "facing": "down", "hp": 100, "dashCooldown": 0},
            {"id": "m5", "position": [434, 805], "facing": "up", "hp": 100, "dashCooldown": 0},
            {"id": "m6", "position": [438, 803], "facing": "left", "hp": 100, "dashCooldown": 0},
        ]
        enemies2 = [
            {"id": "e1", "teamId": "tA", "position": [421, 803], "facing": "right", "hp": 100, "dashCooldown": 1, "seenBy": ["m0", "m1", "m2"]},
            {"id": "e2", "teamId": "tB", "position": [434, 803], "facing": "right", "hp": 100, "dashCooldown": 1, "seenBy": ["m3", "m4", "m5", "m6"]},
        ]
        s_vol = PlayerResponse.model_validate(
            {"roundId": "r-7vol", "turnNo": 20, "size": [823, 823], "cells": cells, "mice": mice7, "enemy": enemies2}
        )
        cmd_vol = BotStrategy(explicit_center=(411, 411)).decide(s_vol)
        d1 = [c for c in cmd_vol.mice if c.target == "e1"]
        d2 = [c for c in cmd_vol.mice if c.target == "e2"]
        self.assertGreaterEqual(len(d1), 3)
        self.assertGreaterEqual(len(d2), 3)
        self.assertEqual(len(d1) + len(d2), 6)

        # 2) Compass Formation with 7 mice uses all 3 lanes & distinct facings
        mice7_pat = [
            {"id": f"p{i}", "position": [425 + (i // 3) * 2, 801 + (i % 4)], "facing": "right", "speed": 5, "hp": 100}
            for i in range(7)
        ]
        strat_c7 = BotStrategy(explicit_center=(411, 411))
        lanes = strat_c7._compute_compass_lanes(
            PlayerResponse.model_validate({"roundId": "r-c7", "turnNo": 1, "mice": mice7_pat}).mice,
            (411, 411),
            392.0,
        )
        self.assertEqual(set(lanes.values()), {"CENTER", "OUTER", "INNER"})
        cmd_p7 = strat_c7.decide(
            PlayerResponse.model_validate(
                {"roundId": "r-c7", "turnNo": 20, "size": [823, 823], "cells": cells, "walls": walls, "mice": mice7_pat}
            )
        )
        self.assertEqual(len(cmd_p7.mice), 7)

    def test_patch_immunity_up_to_8_and_recall_gt2(self) -> None:
        cells = [[x, y] for x in range(415, 435) for y in range(801, 806)]
        # 1) immunityTurns == 8 bans walked[:3], no dash and no target lock
        strat = BotStrategy(explicit_center=(411, 411))
        s8 = PlayerResponse.model_validate(
            {
                "roundId": "r-imm8",
                "turnNo": 20,
                "size": [823, 823],
                "cells": cells,
                "mice": [{"id": "m1", "position": [418, 803], "facing": "right", "hp": 100, "dashCooldown": 0}],
                "enemy": [
                    {
                        "id": "e_imm8",
                        "position": [424, 803],
                        "facing": "right",
                        "hp": 20,
                        "immunityTurns": 8,
                        "seenBy": ["m1"],
                        "walked": [[421, 803], [422, 803], [423, 803], [424, 803]],
                    }
                ],
            }
        )
        cmd8 = strat.decide(s8)
        self.assertIsNone(cmd8.mice[0].target)
        self.assertNotEqual(strat.primary_target_id, "e_imm8")
        self.assertIn((421, 803), strat.world.blocked_spawn_cells)
        self.assertIn((423, 803), strat.world.blocked_spawn_cells)

        # 2) immunityTurns == 2: no dash spent, but pursuit/setup starts!
        s2 = PlayerResponse.model_validate(
            {
                "roundId": "r-imm2",
                "turnNo": 20,
                "size": [823, 823],
                "cells": cells,
                "mice": [{"id": "m1", "position": [416, 803], "facing": "left", "hp": 100, "dashCooldown": 0}],
                "enemy": [{"id": "e_imm2", "position": [425, 803], "facing": "right", "hp": 40, "immunityTurns": 2, "seenBy": ["m1"]}],
            }
        )
        strat2 = BotStrategy(explicit_center=(411, 411))
        cmd2 = strat2.decide(s2)
        self.assertIsNone(cmd2.mice[0].target)
        self.assertEqual(strat2.primary_target_id, "e_imm2")
        self.assertTrue(cmd2.mice[0].path)

        # 3) > 2 alive mice never triggers recall even when all hp <= 30 and cheese == 0
        strat_r3 = BotStrategy(explicit_center=(411, 411))
        for t in (100, 101, 102):
            cmd_r3 = strat_r3.decide(
                PlayerResponse.model_validate(
                    {
                        "roundId": "r-no-recall-3",
                        "turnNo": t,
                        "size": [823, 823],
                        "cells": [[20, 411], [21, 411], [22, 411]],
                        "mice": [
                            {"id": f"m{i}", "position": [20 + i, 411], "hp": 20, "pocket": {"cheese": 0}}
                            for i in range(3)
                        ],
                    }
                ),
                turns_remaining_hint=100,
            )
            self.assertFalse(bool(cmd_r3.recall))


if __name__ == "__main__":
    unittest.main()
