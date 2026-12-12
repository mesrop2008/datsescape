"""Regression tests for the live runner's delivery strategy."""

import unittest
from unittest.mock import Mock, patch

from maze_sim import simulate

from src.config import Settings
from src.delivery import DeliveryStrategy, TurnMap, neighbors
from src.models import EnemyMouse, Mouse, PlayerResponse
from src.runner import BotRunner
from src.hunt import HuntStrategy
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
    def test_two_empty_mice_can_finish_together_but_protect_cargo(self):
        mice = [
            {"id": "a", "position": [5, 30], "facing": "right"},
            {"id": "b", "position": [10, 26], "facing": "down"},
        ]
        enemy = [{"id": "target", "position": [10, 30], "facing": "right", "hp": 80, "seenBy": ["a", "b"]}]
        cells = [[x, y] for x in range(4, 18) for y in range(25, 32)]

        def decide():
            return DeliveryStrategy().decide(arena(cells=cells, mice=mice, enemy=enemy)).mice

        actions = decide()
        self.assertEqual([c.target for c in actions], ["target", "target"])
        self.assertEqual({tuple(c.path[-2]) for c in actions}, {(9, 30), (10, 29)})
        mice[0]["pocket"] = {"coins": 1}
        self.assertTrue(all(c.target is None for c in decide()))

    def test_empty_batch_does_not_send_rejected_post(self):
        state = arena(cells=[[5, 30]], walls=[[4, 30], [6, 30], [5, 29], [5, 31]])
        client = Mock(last_limit_wait_ms=0)
        client.get_arena.return_value = (state, {})
        with patch("src.runner.JsonlRoundLogger"), patch("src.runner.time.sleep"):
            runner = BotRunner(Settings(token="test", base_url="http://localhost"), client=client)
            runner.run_once()
        client.send_move.assert_not_called()

    def test_new_speed_and_dash_limits_respect_server_speed(self):
        base = Mouse(id="a", position=[8, 30])
        boots = EnemyMouse(id="b", position=[16, 30], equipment={"boots": 1}, pocket={"cheese": 1})
        self.assertEqual((base.speed, base.dash_range, base.boosted_dash_range), (8, 11, 14))
        self.assertEqual((boots.speed, boots.dash_range, boots.max_dash), (10, 13, 16))
        slow = Mouse(id="c", position=[5, 30], speed=5, equipment={"boots": 1})
        cmd = DeliveryStrategy().decide(arena(mice=[slow], evacuationCells=[[30, 30]]))
        self.assertEqual(len(cmd.mice[0].path), 5)

    def test_heal_loaded_mouse_above_lethal_ball_threshold(self):
        for hp, stock, used in [(75, 4, 1), (25, 3, 2), (25, 1, 1)]:
            m = {"id": "m", "position": [5, 30], "hp": hp, "pocket": {"cheese": stock, "coins": 7}}
            action = DeliveryStrategy().decide(arena(mice=[m])).mice[0]
            self.assertEqual(action.heal, used)
            self.assertIsNone(action.path)

    def test_ball_does_not_erase_route_or_permit_crossing(self):
        state = arena(evacuationCells=[[30, 30]], traps=[{"position": [9, 29], "facing": "down"}])
        bot = DeliveryStrategy()
        action = bot.decide(state).mice[0]
        board = TurnMap(bot.world, state)
        self.assertIn((5, 30), board.field(board.exits, board.starts))
        self.assertEqual(action.path[-1], [8, 30])

    def test_stalled_group_finds_a_promising_portal_without_assuming_landing(self):
        # Replay pattern: a portal previously revealed a disconnected inner corridor.
        cells = {(x, 30) for x in range(4, 10)} | {(x, 30) for x in range(16, 31)}
        walls = {q for p in cells for q in neighbors(p)} - cells - {(3, 30)}
        bot = DeliveryStrategy()
        bot.decide(arena(cells=list(cells), walls=list(walls)))
        bot.world._record_teleport_outcome((9, 30), (16, 30), 1)
        state = arena(14, cells=list(cells), walls=list(walls))
        action = bot.decide(state).mice[0]
        self.assertEqual(action.path, [[6, 30], [7, 30], [8, 30], [9, 30]])
        self.assertFalse(bot.world.teleport_links)

    def test_late_fresh_wave_switches_without_sacrificing_a_delivery(self):
        fresh = [{"id": str(i), "position": [18 + i, 411]} for i in range(7)]
        late = PlayerResponse(
            roundId="late", turnNo=880, size=[823, 823], mice=fresh, cells=[[x, 411] for x in range(15, 40)]
        )
        bot = DeliveryStrategy()
        bot.decide(late)
        self.assertIsNotNone(bot.patrol)
        bot.decide(PlayerResponse(roundId="late", turnNo=881, size=[823, 823]))
        self.assertIsNone(bot.patrol)
        late.mice[0].pocket.coins = 4
        late.turnNo = 888
        bot.decide(late)
        self.assertIsNone(bot.patrol)

    def test_extended_enemy_reach_can_trigger_guard(self):
        state = arena(
            mice=[{"id": "m", "position": [17, 30], "hp": 50, "facing": "right"}],
            enemy=[{"id": "e", "position": [5, 30], "facing": "right"}],
        )
        self.assertEqual(DeliveryStrategy().decide(state).mice[0].facing, "left")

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
            self.assertIsInstance(runner.strategy, HuntStrategy)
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
            self.assertLessEqual(len(c.path), 8)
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
        self.assertEqual(cmd.mice[0].path[-1], [16, 32])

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
        self.assertEqual(c.path[-1], [13, 30])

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
