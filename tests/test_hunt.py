"""Synthetic arenas for the default hunting planner. No client or log files."""
import time
import unittest

from src.hunt import FACINGS, HuntMap, HuntStrategy
from src.models import PlayerResponse

FLOOR = [(x, y) for x in range(35, 75) for y in range(35, 75)]


def mouse(i, x, y, facing="right", **kwargs):
    return dict(id=str(i), position=[x, y], facing=facing, **kwargs)


def arena(mice, enemies=(), turn=1, **kwargs):
    return PlayerResponse(roundId="hunt", turnNo=turn, size=[823, 823],
                          cells=kwargs.pop("cells", FLOOR), mice=mice, enemy=list(enemies), **kwargs)


def enemy(x=55, y=50, hp=100, **kwargs):
    return mouse("e", x, y, hp=hp, dashCooldown=kwargs.pop("dashCooldown", 3),
                 seenBy=kwargs.pop("seenBy", list("0123456")), **kwargs)


class HuntTests(unittest.TestCase):
    def actions(self, mice, foes, **kwargs):
        return HuntStrategy().decide(arena(mice, foes, **kwargs)).mice

    def test_three_distinct_vectors_and_no_duplicate_stop(self):
        mice = [mouse(0, 50, 50), mouse(1, 50, 49), mouse(2, 55, 45, "down"), mouse(3, 60, 50, "left")]
        hits = [c for c in self.actions(mice, [enemy()]) if c.target]
        self.assertEqual(len(hits), 3)
        self.assertEqual({tuple(c.path[-2]) for c in hits}, {(54, 50), (55, 49), (56, 50)})
        self.assertFalse(any(c.target for c in self.actions(mice[:2], [enemy(hp=80)])))

    def test_kill_away_from_exit_and_selective_boost(self):
        hunter = mouse(0, 60, 50, "left", pocket={"cheese": 1, "coins": 4})
        for x, boosted in [(48, False), (45, True)]:
            hit = self.actions([hunter], [enemy(x, hp=50, facing="left")])[0]
            self.assertEqual(hit.target, "e")
            self.assertEqual(bool(hit.boost), boosted)
        for foe in [enemy(45, hp=51, facing="left"), enemy(44, hp=20), enemy(48, hp=20, seenBy=[]),
                    enemy(48, hp=20, immunityTurns=1), enemy(48, hp=20, equipment={"armor": 1})]:
            self.assertIsNone(self.actions([hunter], [foe])[0].target)

    def test_armor_absorbs_strongest(self):
        mice = [mouse(0, 50, 50), mouse(1, 55, 45, "down")]
        for hp, count in [(30, 2), (31, 0)]:
            hits = self.actions(mice, [enemy(hp=hp, equipment={"armor": 1})])
            self.assertEqual(sum(bool(c.target) for c in hits), count)

    def test_phase_one_defense_and_emergency_heal(self):
        foe = enemy(48, dashCooldown=0)
        hurt = mouse(0, 50, 50, hp=50, pocket={"cheese": 2})
        guard = self.actions([hurt], [foe])[0]
        self.assertEqual(guard.facing, "left")
        self.assertIsNone(guard.heal)
        hurt["hp"] = 25
        self.assertEqual(self.actions([hurt], [])[0].heal, 1)
        side = mouse("side", 50, 45, "down")
        self.assertEqual(self.actions([hurt], [foe, side])[0].heal, 2)

    def test_ball_lane_and_active_hatch(self):
        bot = HuntStrategy()
        cells = [(x, 50) for x in range(40, 70)]
        state = arena([mouse(0, 50, 50)], [enemy(58, hp=50)], cells=cells,
                      traps=[dict(type="ball", position=[51, 50], facing="right")])
        action = bot.decide(state).mice[0]
        self.assertIn((66, 50), bot.world.verified_safe_cells)
        board = HuntMap(bot.world, state, time.monotonic()+1)
        self.assertFalse(board.balls.intersection(map(tuple, action.path or [])))
        self.assertIsNone(action.target)
        bot.world._record_known_trap((49, 50), "hatch", 1)
        self.assertIn((49, 50), HuntMap(bot.world, arena(state.mice, turn=6), time.monotonic()+1).blocked)

    def test_packs_and_rotation(self):
        bot = HuntStrategy()
        mice = [mouse(i, 50+i, 50, immunityTurns=5) for i in range(7)]
        cmd = bot.decide(arena(mice))
        self.assertEqual(sorted(bot.groups.values()), [0]*4+[1]*3)
        self.assertEqual(list(bot.roles.values()).count("POINT"), 2)
        self.assertTrue(all(c.path or c.facing for c in cmd.mice))
        mice[0]["hp"] = 50
        bot.decide(arena(mice, turn=2))
        self.assertNotEqual(bot.roles["0"], "POINT")
        self.assertEqual(list(bot.roles.values()).count("POINT"), 2)

    def test_ambush_before_immunity_expires(self):
        mice = [mouse(i, 50, 49+i) for i in range(3)]
        bot = HuntStrategy()
        setup = bot.decide(arena(mice, [enemy(immunityTurns=1)]))
        for c in setup.mice:
            self.assertIsNone(c.target)
            m = mice[int(c.id)]
            if c.facing:
                m["facing"] = c.facing
            elif c.path:
                x, y = (c.path[-2] if len(c.path)>1 else m["position"])
                a, b = c.path[-1]
                m.update(position=[a,b], facing={(1,0):"right",(-1,0):"left",(0,1):"down",(0,-1):"up"}[a-x,b-y])
        self.assertEqual(len({m["facing"] for m in mice}), 3)
        hits = bot.decide(arena(mice, [enemy()], turn=2))
        self.assertEqual(sum(bool(c.target) for c in hits.mice), 3)

    def test_independent_kills_beat_single_rich_target(self):
        mice = [mouse(0, 50, 50), mouse(1, 50, 51, "down")]
        foes = [enemy(55, 55, hp=80, pocket={"coins": 4}),
                mouse("a", 54, 50, hp=20, seenBy=["0"], dashCooldown=3),
                mouse("b", 50, 55, hp=20, seenBy=["1"], dashCooldown=3)]
        self.assertEqual({c.target for c in self.actions(mice, foes)}, {"a", "b"})

    def test_follow_up_only_when_bag_visible(self):
        bot = HuntStrategy()
        m = mouse(0, 50, 50)
        self.assertEqual(bot.decide(arena([m], [enemy(hp=50)])).mice[0].target, "e")
        m.update(position=[54, 50], dashCooldown=3)
        cmd = bot.decide(arena([m], turn=2, bags=[dict(position=[55, 50], coins=3)]))
        self.assertEqual(cmd.mice[0].path[-1], [55, 50])

    def test_teleported_mouse_rejoins_instead_of_diving(self):
        bot = HuntStrategy()
        mice = [mouse(i, 40+i, 50) for i in range(4)]
        bot.decide(arena(mice))
        mice[0]["position"] = [64, 50]
        cmd = bot.decide(arena(mice, [enemy(68, hp=20, seenBy=["0"])], turn=2,
                               moves=[dict(mouseId="0", action="move", reason="teleport", position=[64, 50])]))
        action = next(c for c in cmd.mice if c.id == "0")
        self.assertEqual(bot.roles["0"], "REJOIN_PACK")
        self.assertIsNone(action.target)
        self.assertLess(action.path[-1][0], 64)

    def test_rich_target_on_cooldown_can_be_finished_in_two_turns(self):
        mice = [mouse(0, 50, 49), mouse(1, 50, 51), mouse(2, 55, 45, "down")]
        foe = enemy(hp=80, equipment={"armor": 1}, pocket={"coins": 3})
        hits = [c for c in self.actions(mice, [foe]) if c.target]
        self.assertEqual(len(hits), 2)
        self.assertFalse(any(c.boost for c in hits))
        foe["dashCooldown"] = 1
        self.assertFalse(any(c.target for c in self.actions(mice, [foe])))

    def test_one_slot_per_direction_even_for_incoming_hits(self):
        m = mouse(0, 50, 50, hp=50, equipment={"armor": 1})
        state = arena([m], [mouse("a", 46, 50), mouse("b", 48, 50)])
        bot = HuntStrategy()
        bot.world.update(state)
        board = HuntMap(bot.world, state, time.monotonic()+1)
        self.assertEqual(board.threats["0"]["right"], 0)

    def test_protected_attacker_can_finish_but_protected_target_cannot_be_hit(self):
        attacker = mouse(0, 50, 50, immunityTurns=5)
        self.assertEqual(self.actions([attacker], [enemy(hp=50)])[0].target, "e")
        self.assertIsNone(self.actions([attacker], [enemy(hp=50, immunityTurns=1)])[0].target)
        attacker["dashCooldown"] = 1
        self.assertIsNone(self.actions([attacker], [enemy(hp=50)])[0].target)

    def test_preserve_immunity_when_unprotected_finisher_is_available(self):
        mice = [mouse(0, 53, 50, immunityTurns=7), mouse(1, 50, 50)]
        hits = [c.id for c in self.actions(mice, [enemy(hp=50)]) if c.target]
        self.assertEqual(hits, ["1"])

    def test_isolated_healthy_mouse_must_not_pull_pack_away(self):
        # The isolated member sorts first on HP and ID, but has no support.
        mice = [mouse(0, 70, 50), mouse(1, 42, 50, hp=90), mouse(2, 43, 50, hp=80)]
        bot = HuntStrategy()
        self.assertEqual(bot.packs(arena(mice))[0][0].id, "1")

    def test_low_hp_breaks_contact_before_enemy_cooldown_expires(self):
        mice = [mouse(0, 55, 50, hp=20, dashCooldown=2)]
        foe = enemy(49, 50, dashCooldown=1, immunityTurns=4)
        cmd = self.actions(mice, [foe])[0]
        self.assertTrue(cmd.path)
        x, y = cmd.path[-1]
        self.assertGreater(abs(x-49) + abs(y-50), 12)

    def test_poll_delay_compensates_transit_only(self):
        from src.runner import _next_poll_delay
        self.assertAlmostEqual(_next_poll_delay(1, 240, 0), .905)
        self.assertAlmostEqual(_next_poll_delay(1, 240, 240), 1.025)
        self.assertAlmostEqual(_next_poll_delay(.01, 850, 0), .04)


    def test_wave_uses_single_exit_even_when_fighters_wait_outside(self):
        room = [(x, y) for x in range(49, 52) for y in range(49, 52)] + [(50, 52)]
        cells = room + [(x, y) for x in range(45, 56) for y in range(53, 60)]
        walls = [(48, 50), (52, 50), (50, 48), (49, 52), (51, 52)]
        mice = [mouse(i, x, y) for i, (x, y) in enumerate(room[3:])]
        bot = HuntStrategy()
        first = bot.decide(arena(mice, cells=room, walls=walls))
        probes = [a for a in first.mice if a.path]
        self.assertEqual([(a.id, a.path) for a in probes], [("6", [[50, 53]])])
        self.assertTrue(all(a.path or a.facing == "down" for a in first.mice))

        # With sight beyond the door, neither a tempting target nor
        # a teammate crossing first should keep anyone in the room.
        mice[6]["position"] = [50, 53]
        cmd = bot.decide(arena(mice, [enemy(48, 54, hp=20)], cells=cells, walls=walls, turn=2))
        self.assertEqual(len(cmd.mice), 7)
        self.assertTrue(all(a.path and not a.target and a.path[-1][1] > 53 for a in cmd.mice))
        self.assertEqual(len({tuple(a.path[-1]) for a in cmd.mice}), 7)
        self.assertTrue(all(len(a.path) <= 8 for a in cmd.mice))

    def test_reentry_denied_does_not_seal_exit_for_rest_of_wave(self):
        w = HuntStrategy().world
        w.update(arena([mouse(0, 50, 50), mouse(1, 50, 49)]))
        w.record_sent_commands({"0": [(50, 51), (50, 52), (50, 53)]}, 1)
        w.update(arena([mouse(0, 50, 53, immunityTurns=7), mouse(1, 50, 49)], turn=2,
                       moves=[dict(mouseId="0", action="move", completed=True, steps=3)]))
        w.record_sent_commands({"0": [(50, 52)]}, 2)
        w.update(arena([mouse(0, 50, 53, immunityTurns=6), mouse(1, 50, 49)], turn=3,
                       moves=[dict(mouseId="0", action="move", reason="spawn", steps=0)]))
        self.assertIn((50, 52), w.current_wave_spawn_cells)
        self.assertIn((50, 52), w.walkable_cells)
        self.assertNotIn((50, 52), w.blocked_spawn_cells)
        w.record_sent_commands({"0": [(51, 53)]}, 3)
        w.update(arena([mouse(0, 50, 53, immunityTurns=5), mouse(1, 50, 49)], turn=4,
                       moves=[dict(mouseId="0", action="move", reason="spawn", steps=0)]))
        self.assertIn((51, 53), w.blocked_spawn_cells)

    def test_cover_turn_with_second_direction_if_no_other_kill(self):
        mice = [mouse(0, 50, 50), mouse(1, 55, 45, "down")]
        cmd = self.actions(mice, [enemy(hp=50)])
        # 50 back damage becomes 20 on a turn. Add a 30-point side hit.
        self.assertEqual([a.target for a in cmd], ["e", "e"])
        self.assertEqual({tuple(a.path[-2]) for a in cmd}, {(54, 50), (55, 49)})

    def test_escape_dash_needs_a_safe_target_on_cooldown(self):
        hurt = mouse(0, 50, 50, hp=20)
        threat = enemy(46, 50, dashCooldown=0)
        mark = mouse("far", 61, 50, hp=100, dashCooldown=2, seenBy=["0"])
        self.assertEqual(self.actions([hurt], [threat, mark])[0].target, "far")
        mark["dashCooldown"] = 1
        self.assertIsNone(self.actions([hurt], [threat, mark])[0].target)
        mark["dashCooldown"] = 2
        self.assertIsNone(self.actions([hurt], [mark])[0].target)

    def test_do_not_spend_dash_on_spawn_decay(self):
        bot = HuntStrategy()
        hunter = mouse(0, 50, 50)
        bot.decide(arena([hunter], [enemy(hp=30, seenBy=[])]))
        cmd = bot.decide(arena([hunter], [enemy(hp=20)], turn=2))
        self.assertFalse(any(c.target for c in cmd.mice))
        cmd = bot.decide(arena([hunter], [enemy(56, hp=20)], turn=3))
        self.assertEqual(cmd.mice[0].target, "e")

    def test_projected_side_hit_triggers_early_withdrawal(self):
        # The mouse has 60 HP now but only 30 after the side hit.
        mice = [mouse(0, 50, 50, "up", hp=60), mouse(1, 50, 49), mouse(2, 50, 51)]
        actions = self.actions(mice, [enemy(45, 50, dashCooldown=0)])
        hurt = next(a for a in actions if a.id == "0")
        x, y = hurt.path[-1]
        self.assertGreater(abs(x-45) + abs(y-50), 12)

    def test_pick_target_on_cooldown_over_one_that_can_dash_away(self):
        ready = enemy(53, 50, hp=20, dashCooldown=0)
        cooling = mouse("cooling", 56, 49, hp=20, dashCooldown=2, seenBy=["0"])
        self.assertEqual(self.actions([mouse(0, 50, 50)], [ready, cooling])[0].target, "cooling")

    def test_two_turn_attack_requires_healthy_backup_and_quiet_landing(self):
        mice = [mouse(0, 50, 49), mouse(1, 50, 51), mouse(2, 55, 45, "down")]
        cmd = self.actions(mice, [enemy()])
        self.assertIn(sum(bool(a.target) for a in cmd), (1, 2))
        self.assertFalse(any(a.target for a in self.actions(mice, [enemy(dashCooldown=1)])))
        for m in mice:
            m["hp"] = 20
        self.assertFalse(any(a.target for a in self.actions(mice, [enemy()])))

    def test_team_damage_lead_matters_more_than_last_hit(self):
        target = enemy(hp=20, teamId="red", facing="left")
        rival = mouse("guard", 55, 57, "up", teamId="green", dashCooldown=0)
        mice = [mouse(0, 50, 50), mouse(1, 55, 45, "down")]
        # Either mouse kills alone but 20 or 30 does not beat a rival 30.
        cmd = self.actions(mice, [target, rival])
        self.assertEqual(sum(a.target == "e" for a in cmd), 2)
        rival["teamId"] = "red"
        self.assertEqual(sum(a.target == "e" for a in self.actions(mice, [target, rival])), 1)

    def test_contested_opener_needs_a_damage_lead_and_ready_rival(self):
        target = enemy(hp=80, teamId="red")
        rival = mouse("other", 55, 61, "up", teamId="green", dashCooldown=0)
        hunter = mouse(0, 50, 50)
        self.assertEqual(self.actions([hunter], [target, rival])[0].target, "e")
        rival["dashCooldown"] = 1
        self.assertIsNone(self.actions([hunter], [target, rival])[0].target)

    def test_allied_origin_must_be_vacated_during_dash_phase(self):
        first = mouse(0, 50, 50)
        second = mouse(1, 54, 50, "down")
        enemies = [enemy(hp=50), mouse("other", 54, 55, "down", hp=50,
                                       seenBy=["1"], dashCooldown=2)]
        hits = self.actions([first, second], enemies)
        self.assertEqual({a.target for a in hits}, {"e", "other"})
        second["dashCooldown"] = 1
        self.assertFalse(any(a.target for a in self.actions([first, second], enemies)))

    def test_no_idle_tail_recall_before_kill_or_round_end(self):
        bot = HuntStrategy()
        solo = [mouse(0, 50, 50)]
        for t in range(1, 12):
            self.assertFalse(bot.decide(arena(solo, turn=t)).recall)
        self.assertFalse(bot.decide(arena(solo, turn=12), turns_remaining_hint=20).recall)
        shot = bot.decide(arena(solo, [enemy(hp=20)], turn=13))
        self.assertEqual(shot.mice[0].target, "e")
        for t in range(14, 26):
            cmd = bot.decide(arena(solo, turn=t))
        self.assertTrue(cmd.recall)

    def test_rally_around_wall_uses_corridor_distance(self):
        # The two sides are four cells apart but 32 steps by corridor.
        cells = [(x, y) for x in (45, 49) for y in range(40, 55)]
        cells += [(x, 54) for x in range(46, 49)]
        walls = [(x, y) for x in (44, 46, 48, 50) for y in range(39, 54)]
        walls += [(45, 39), (49, 39)]
        mice = [mouse(0, 45, 40, hp=80), mouse(1, 49, 40, hp=50), mouse(2, 49, 41, hp=50)]
        cmd = HuntStrategy().decide(arena(mice, cells=cells, walls=walls))
        self.assertTrue(all(a.path and a.path[-1][1] >= 46 for a in cmd.mice))

    def test_console_tracks_dashes_without_claiming_unconfirmed_kills(self):
        from unittest.mock import Mock, patch
        from src.config import Settings
        from src.runner import BotRunner
        from src.models import CommandPlayer
        with patch("src.runner.JsonlRoundLogger"):
            runner = BotRunner(Settings(token="test", base_url="http://localhost"), client=Mock())
        mice = [mouse(0, 50, 50), mouse(1, 55, 45, "down")]
        state = arena(mice, [enemy(hp=50)])
        runner._track_combat(state, HuntStrategy().decide(state))
        runner._tracked_round_id = "hunt"
        runner._last_turn_key = ("hunt", 1)
        moves = [dict(mouseId=str(i), action="dash", completed=True) for i in range(2)]
        runner._track_combat(arena(mice, turn=2, moves=moves), CommandPlayer(roundId="hunt", turnNo=2))
        self.assertEqual((runner._dash_count, runner._vanished_targets), (2, 1))
        self.assertEqual(runner._est_evac_points, 0)

    def test_blind_door_gets_a_single_scout(self):
        room = [(x, y) for x in range(49, 52) for y in range(49, 52)]
        mice = [mouse(i, x, y, "up") for i, (x, y) in enumerate(room[2:])]
        actions = self.actions(mice, [], cells=room, walls=[(48, 50), (52, 50), (50, 48)])
        self.assertEqual([a.path for a in actions if a.path], [[[50, 52]]])
        self.assertTrue(all(a.path or a.facing == "down" for a in actions))

    def test_lag_compensation_bounded_and_excludes_limiter(self):
        from src.runner import _next_poll_delay
        self.assertAlmostEqual(_next_poll_delay(1, 900, 0), .725)
        self.assertAlmostEqual(_next_poll_delay(1, 900, 800), .975)

    def test_rival_damage_is_not_pooled_across_teams(self):
        target = enemy(hp=20, teamId="red")
        rivals = [mouse("a", 55, 55, "up", teamId="blue"),
                  mouse("b", 55, 45, "down", teamId="green"),
                  mouse("c", 56, 55, "up", teamId="blue")]
        state = arena([mouse(0, 50, 50)], [target] + rivals)
        bot = HuntStrategy()
        bot.world.update(state)
        board = HuntMap(bot.world, state, time.monotonic() + 1)
        self.assertEqual(board.rival_attacks(state.enemy[0]), {"blue": {"up"}, "green": {"down"}})

    def test_seven_vs_ten_budget(self):
        bot = HuntStrategy()
        mice = [mouse(i, 48+i, 50, FACINGS[i%4]) for i in range(7)]
        foes = [mouse("foe"+str(i), 43+4*(i%5), 46+9*(i//5), FACINGS[i%4],
                      seenBy=list("0123456"), hp=50, dashCooldown=2) for i in range(10)]
        elapsed = []
        for turn in range(10):
            state = arena(mice, foes, turn)
            start = time.perf_counter()
            cmd = bot.decide(state)
            elapsed.append(1000*(time.perf_counter()-start))
            self.assertEqual(len(cmd.mice), 7)
            self.assertTrue(any(c.target for c in cmd.mice))
        self.assertLess(max(elapsed), 40)

    def test_pure_hunt_ignores_exit_splits_packs_and_keeps_heal_cheese(self):
        # 1) Pure hunt: mouse with 5 coins near evacuationCells ignores exit and keeps hunting
        bot = HuntStrategy()
        state = arena([mouse(0, 50, 50, pocket={"coins": 5})], [enemy(55, 50, hp=50)], evacuationCells=[[49, 50]])
        cmd = bot.decide(state)
        self.assertEqual(cmd.mice[0].target, "e")

        # 2) Hurt mouse (hp=50) with 1 cheese does not burn last cheese to boost-dash a 0-coin target
        bot_b = HuntStrategy()
        hurt_boost = mouse(0, 62, 50, "left", hp=50, pocket={"cheese": 1})
        poor_far = enemy(47, 50, hp=50, pocket={"coins": 0})
        cmd_b = bot_b.decide(arena([hurt_boost], [poor_far]))
        self.assertFalse(any(c.boost for c in cmd_b.mice))

        # 3) Two packs split across two separate enemies instead of tunneling on one
        cells_wide = [(x, y) for x in range(30, 80) for y in range(35, 65)]
        bot2 = HuntStrategy()
        mice7 = [mouse(i, 40 + (i % 2) * 30, 50 + (i // 2)) for i in range(7)]
        e_left = enemy(46, 50, hp=100, dashCooldown=3, seenBy=[str(i) for i in range(7)])
        e_right = dict(id="e2", position=[66, 50], facing="right", hp=100, dashCooldown=3, seenBy=[str(i) for i in range(7)])
        cmd2 = bot2.decide(arena(mice7, [e_left, e_right], cells=cells_wide))
        self.assertEqual(len(cmd2.mice), 7)
        pack0_targets = {tuple(c.path[-1]) for c in cmd2.mice if c.id in {"0", "2", "4", "6"} and c.path}
        pack1_targets = {tuple(c.path[-1]) for c in cmd2.mice if c.id in {"1", "3", "5"} and c.path}
        self.assertTrue(any(p[0] < 55 for p in pack0_targets))
        self.assertTrue(any(p[0] > 55 for p in pack1_targets))

    def test_wall_edge_peek_los_and_poor_dive_blocked(self):
        # Enemy at (48, 50) facing right along wall y=49 peeks around corner from (49, 50) to see (49, 51)
        bot = HuntStrategy()
        walls = [(x, 49) for x in range(44, 49)]
        m = mouse(0, 49, 51, hp=50)
        foe = enemy(48, 50, dashCooldown=0)
        state = arena([m], [foe], walls=walls)
        bot.world.update(state)
        board = HuntMap(bot.world, state, time.monotonic() + 1)
        self.assertTrue(board.visible(state.enemy[0], (49, 51)))

        # Poor dive into 2+ counters when hp=50 without armor and enemy coins==0 is forbidden
        # g1/g2 at x=61 cannot reach start (50,50) [stop dist=12 > 11], but reach stop_cell (53,50) [stop dist=9 <= 11]
        hurt = mouse(0, 50, 50, "right", hp=50)
        poor_target = enemy(54, 50, hp=50, pocket={"coins": 0})
        g1 = mouse("g1", 61, 48, "down", hp=100, dashCooldown=0)
        g2 = mouse("g2", 61, 52, "up", hp=100, dashCooldown=0)
        hits = [c for c in self.actions([hurt], [poor_target, g1, g2]) if c.target]
        self.assertEqual(len(hits), 0)

    def test_ball_ray_verified_safe_and_immunity2_and_recall(self):
        bot = HuntStrategy()
        cells = [(x, 50) for x in range(40, 70)]
        walls = [(39, 50), (70, 50)]
        state = arena([mouse(0, 42, 50)], [], cells=cells, walls=walls,
                      traps=[dict(type="ball", position=[55, 50], facing="right")])
        bot.decide(state)
        # Entire wall-to-wall ball ray (even behind ball at 45,50) marked verified_safe
        self.assertIn((45, 50), bot.world.verified_safe_cells)
        self.assertIn((65, 50), bot.world.verified_safe_cells)

        # immunityTurns == 2 prepares without spending dash
        bot2 = HuntStrategy()
        cmd_imm2 = bot2.decide(arena([mouse(0, 50, 50)], [enemy(55, 50, hp=40, immunityTurns=2)]))
        self.assertIsNone(cmd_imm2.mice[0].target)
        self.assertTrue(cmd_imm2.mice[0].path)

        # Recall triggers on <= 2 crippled mice after 2 turns, never on 3 mice
        bot_r = HuntStrategy()
        for t in (10, 11):
            res_r = bot_r.decide(arena([mouse(0, 50, 50, hp=25), mouse(1, 51, 50, hp=30)], [], turn=t), turns_remaining_hint=100)
        self.assertTrue(res_r.recall)

        bot_r3 = HuntStrategy()
        for t in (10, 11, 12):
            res_r3 = bot_r3.decide(arena([mouse(i, 50 + i, 50, hp=20) for i in range(3)], [], turn=t), turns_remaining_hint=100)
            self.assertFalse(bool(res_r3.recall))

    def test_healthy_mouse_moves_instead_of_turning_and_kills_past_two_counters(self):
        # 1) 100-HP mouse with single 50-HP backstab threat does not freeze in facing-only reflex
        foe_behind = enemy(47, 50, facing="right", dashCooldown=0, seenBy=[])
        healthy = mouse(0, 50, 50, "right", hp=100, dashCooldown=3)
        cmd = self.actions([healthy], [foe_behind])[0]
        self.assertIsNone(cmd.facing)
        self.assertTrue(bool(cmd.path))

        # 2) 100-HP mouse is not blocked from killing a 50-HP target by 2 nearby counters
        target_foe = enemy(54, 50, hp=50, pocket={"coins": 0})
        g1 = mouse("g1", 61, 48, "down", hp=100, dashCooldown=0)
        g2 = mouse("g2", 61, 52, "up", hp=100, dashCooldown=0)
        attacker = mouse(0, 50, 50, "right", hp=100)
        hits = [c for c in self.actions([attacker], [target_foe, g1, g2]) if c.target]
        self.assertEqual([c.target for c in hits], ["e"])

    def test_straggler_regroups_full_speed_and_pack_keeps_majority_point(self):
        # 5 mice clustered at x=45..47, 1 lone mouse far away at x=68 (merged 6-mouse pack)
        mice6 = [
            mouse("straggler", 68, 50, hp=100),
            mouse("c0", 45, 50, hp=100),
            mouse("c1", 46, 50, hp=80),
            mouse("c2", 45, 51, hp=80),
            mouse("c3", 46, 51, hp=80),
            mouse("c4", 47, 50, hp=80),
        ]
        bot = HuntStrategy()
        cmd = bot.decide(arena(mice6))
        self.assertEqual(bot.roles["c0"], "POINT")
        strag_cmd = next(c for c in cmd.mice if c.id == "straggler")
        self.assertIsNotNone(strag_cmd.path)
        self.assertGreaterEqual(len(strag_cmd.path), 4)
        self.assertLess(strag_cmd.path[-1][0], 65)

    def test_follower_advances_multiple_steps_across_unverified_floor_in_combat(self):
        mice = [mouse(0, 40, 50, hp=100), mouse(1, 40, 51, hp=100)]
        foe = enemy(56, 51, hp=100, dashCooldown=3, seenBy=["0", "1"])
        cmd = self.actions(mice, [foe])
        follower = next(c for c in cmd if c.id == "1")
        self.assertIsNotNone(follower.path)
        self.assertGreaterEqual(len(follower.path), 5)
