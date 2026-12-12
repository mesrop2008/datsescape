"""Regression tests for the live runner's delivery strategy."""

import unittest
from unittest.mock import Mock, patch

from maze_sim import simulate

from src.config import Settings
from src.delivery import DeliveryStrategy, TurnMap, neighbors
from src.models import PlayerResponse
from src.runner import BotRunner
from src.world import manhattan


def arena(turn=0, cells=None, mice=None, **kwargs):
    return PlayerResponse.model_validate(
        dict(
            roundId="round",
            turnNo=turn,
            size=[61, 61],
            cells=cells if cells is not None else [[x, 30] for x in range(4, 31)],
            mice=mice if mice is not None else [{"id": "m", "position": [5, 30], "facing": "right"}],
            **kwargs,
        )
    )


class TestDelivery(unittest.TestCase):
    def test_default_runner_and_evacuation_accounting(self):
        # Alive before evacuation, absent after it. A death, a survivor, and
        # a recalled mouse must not increase the evacuation counter.
        state = arena(
            5,
            mice=[{"id": "survivor", "position": [7, 30]}],
            moves=[
                {"mouseId": "courier", "alive": True, "position": [30, 30]},
                {"mouseId": "survivor", "alive": True},
                {"mouseId": "lost", "alive": False},
                {"mouseId": "recalled", "alive": True, "action": "recall"},
            ],
        )
        client = Mock(last_limit_wait_ms=0)
        client.get_arena.return_value = (state, {})
        client.send_move.return_value = 200, Mock(errors=[])
        with patch("src.runner.JsonlRoundLogger"), patch("src.runner.time.sleep"):
            runner = BotRunner(Settings(token="test", base_url="http://localhost"), client=client)
            self.assertIsInstance(runner.strategy, DeliveryStrategy)
            runner._tracked_round_id = state.roundId
            runner._prev_coins_by_id = {"courier": 3}
            runner.run_once()
        self.assertEqual((runner._evac_count, runner._est_evac_points), (1, 46))

    def test_seven_mice_share_a_narrow_corridor(self):
        mice = [{"id": str(x), "position": [x, 30], "immunityTurns": 8} for x in range(4, 11)]
        state = arena(
            mice=mice,
            evacuationCells=[[30, 30]],
            enemy=[
                {
                    "id": "e",
                    "hp": 20,
                    "position": [12, 30],
                    "immunityTurns": 0,
                    "dashCooldown": 3,
                    "seenBy": [m["id"] for m in mice],
                }
            ],
        )
        cmd = DeliveryStrategy().decide(state)
        self.assertEqual(len(cmd.mice), 7)
        self.assertEqual(len({tuple(c.path[-1]) for c in cmd.mice}), 7)
        for c in cmd.mice:
            self.assertIsNone(c.target)
            self.assertLessEqual(len(c.path), 5)
            self.assertGreater(c.path[-1][0], int(c.id))
            self.assertNotEqual(c.path[-1], [12, 30])

    def test_real_exit_overrides_loot_and_survives_loss_of_sight(self):
        bot = DeliveryStrategy()
        bot.decide(arena(evacuationCells=[[28, 30]]))
        last = arena(
            899,
            mice=[{"id": "m", "position": [25, 30], "hp": 50, "pocket": {"cheese": 1, "coins": 4}}],
            evacuationCells=None,
            coins=[[26, 30]],
            bags=[{"position": [27, 30]}],
        )
        self.assertEqual(bot.decide(last).mice[0].path[-1], [28, 30])
        bot.decide(arena(900, evacuationCells=[[29, 30]]))
        self.assertEqual(bot.world.confirmed_exits, {(28, 30), (29, 30)})
        bot.decide(PlayerResponse(roundId="other", size=[91, 91]))
        self.assertFalse(bot.world.confirmed_exits)
        self.assertEqual(bot.world.exit_point, (45, 45))

    def test_no_recall_when_alone_and_exit_requires_backtracking(self):
        cells = [(x, 30) for x in range(16, 23)] + [(16, 31)] + [(x, 32) for x in range(16, 31)]
        state = arena(
            cells=cells,
            evacuationCells=[[30, 32]],
            mice=[{"id": "m", "position": [22, 30], "hp": 25, "pocket": {"coins": 1}}],
        )
        cmd = DeliveryStrategy().decide(state)
        self.assertFalse(cmd.recall)
        self.assertEqual(cmd.mice[0].path[-1], [17, 30])

    def test_probe_rejected_by_wall_does_not_repeat(self):
        cells = {(5, 30), (6, 30)}
        walls = {q for p in cells for q in neighbors(p)} - cells - {(7, 30), (4, 30)}
        bot = DeliveryStrategy()
        first = bot.decide(arena(cells=list(cells), walls=list(walls)))
        self.assertEqual(first.mice[0].path[:2], [[6, 30], [7, 30]])
        second = bot.decide(
            arena(
                1,
                cells=list(cells),
                mice=[{"id": "m", "position": [6, 30]}],
                moves=[
                    {
                        "mouseId": "m",
                        "action": "move",
                        "steps": 1,
                        "completed": False,
                        "reason": "wall",
                        "position": [6, 30],
                    }
                ],
            )
        )
        self.assertIn((7, 30), bot.world.walls)
        self.assertIn([4, 30], second.mice[0].path)

    def test_bag_coin_heal_and_capacity(self):
        for loot in ({"coins": [[8, 30]]}, {"bags": [{"position": [8, 30]}]}):
            c = DeliveryStrategy().decide(arena(evacuationCells=[[30, 30]], **loot)).mice[0]
            self.assertEqual(c.path[-1], [8, 30])
        full = {"id": "m", "position": [5, 30], "hp": 50, "pocket": {"coins": 5, "cheese": 1}}
        cmd = DeliveryStrategy().decide(arena(mice=[full])).mice[0]
        self.assertEqual(cmd.heal, 1)
        self.assertIsNone(cmd.path)
        full["hp"] = 100
        c = DeliveryStrategy().decide(arena(mice=[full], coins=[[8, 30]], evacuationCells=[[30, 30]])).mice[0]
        self.assertEqual(c.path[-1], [10, 30])

    def test_rolling_ball_bounces_and_blocks_intermediate_steps(self):
        state = arena(
            cells=[(x, y) for x in range(4, 31) for y in range(29, 32) if (x, y) != (9, 31)],
            walls=[[9, 31]],
            traps=[{"position": [9, 28], "facing": "down"}],
            evacuationCells=[[30, 30]],
        )
        bot = DeliveryStrategy()
        cmd = bot.decide(state).mice[0]
        board = TurnMap(bot.world, state)
        self.assertIn((9, 26), board.balls)
        self.assertNotIn((9, 25), board.balls)
        self.assertFalse(board.balls.intersection(map(tuple, cmd.path)))

    def test_trap_cooldown_and_last_safe_step(self):
        bot = DeliveryStrategy()
        bot.decide(arena(evacuationCells=[[30, 30]]))
        hit = arena(
            1,
            mice=[{"id": "m", "position": [8, 30], "hp": 50}],
            moves=[
                {
                    "mouseId": "m",
                    "action": "move",
                    "position": [8, 30],
                    "steps": 3,
                    "reason": "trap",
                    "completed": False,
                    "alive": True,
                }
            ],
        )
        bot.decide(hit)
        self.assertNotIn((8, 30), TurnMap(bot.world, hit).blocked)
        self.assertIn((8, 30), TurnMap(bot.world, arena(4)).expiring)
        self.assertIn((8, 30), TurnMap(bot.world, arena(5)).blocked)

    def test_random_teleport_is_not_a_permanent_shortcut(self):
        bot = DeliveryStrategy()
        bot.decide(arena(evacuationCells=[[30, 30]]))
        bot.decide(
            arena(
                1,
                mice=[{"id": "m", "position": [15, 30]}],
                moves=[
                    {
                        "mouseId": "m",
                        "action": "move",
                        "position": [15, 30],
                        "steps": 2,
                        "reason": "teleport",
                        "completed": False,
                    }
                ],
            )
        )
        self.assertIn((7, 30), bot.world.known_teleports)
        self.assertFalse(bot.world.teleport_links)
        self.assertEqual(manhattan((15, 30), bot.world.last_command_paths["m"][0]), 1)

    def test_guard_before_walk_and_no_guard_against_enemy_facing_away(self):
        mouse = {"id": "m", "position": [10, 30], "facing": "right", "hp": 50}
        enemy = {"id": "e", "position": [6, 30], "facing": "right"}
        for facing in ("right", "left"):
            enemy["facing"] = facing
            cmd = DeliveryStrategy().decide(arena(mice=[mouse], enemy=[enemy], evacuationCells=[[30, 30]]))
            if facing == "right":
                self.assertEqual(cmd.mice[0].facing, "left")
                self.assertIsNone(cmd.mice[0].path)
            else:
                self.assertTrue(cmd.mice[0].path)

    def test_squad_recovers_from_hidden_hatch_collisions(self):
        result = simulate(DeliveryStrategy(), 10, limit=300, sparse=True)
        self.assertGreater(result["evacuated"], 0)
        self.assertEqual(result["remaining"], 0)

    def test_full_expedition_with_fog_and_hidden_hatches(self):
        result = simulate(DeliveryStrategy(), 0, limit=300)
        self.assertGreater(result["evacuated"], 0)
        self.assertGreater(result["coins"], 0)
        self.assertEqual(result["remaining"], 0)
