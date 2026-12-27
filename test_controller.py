"""Run from the repository root. No physics engine, policy, or network needed."""

import unittest
from pathlib import Path

import numpy as np

from controller import FORWARD, HOLD, RETURN, SIDE, STOCK, TURN, Pilot, profiles, roll
from conventions import NOM, SCALE, P, Q
from emit_tuning import emit


def reference(obs):
    return np.linspace(-0.25, 0.22, 16, dtype=np.float32) + 0.25 * obs[41:]


class ReplayTests(unittest.TestCase):
    def setUp(self):
        self.o = np.zeros(57, np.float32)
        self.o[5] = -1.0
        self.p = Pilot(reference, profiles(), start=200)

    def step(self, cmd, steps=1):
        self.o[6:9] = cmd
        for _ in range(steps):
            x = self.p(self.o)
            self.assertTrue(np.isfinite(x).all())
            self.o[41:] = x
        return x

    def test_order_and_speed(self):
        np.testing.assert_equal(P[Q], np.arange(16))
        for v in (-0.05, 0.05):
            goal = NOM + roll(v)[Q] * SCALE
            np.testing.assert_allclose(goal[3::4], -v / 0.081, atol=1e-6)
            np.testing.assert_allclose(goal[2::4], -2 * goal[1::4], atol=1e-6)

    def test_new_episode_is_an_exact_pass_through(self):
        for v in (
            (0, 0, 0),
            (0.25, 0, 0),
            (0.05, 0.05, 0),
            (0.05, 0, 0.005),
            (0, -0.05, 0),
            (0, 0, -0.05),
            (0.001, 0, 0),
            (0, 0.099, 0),
        ):
            self.o[6:9] = v
            for _ in range(10):
                target = reference(self.o)
                np.testing.assert_array_equal(self.step(v), target)
                self.assertEqual(self.p.axis, STOCK)

    def test_entry_debounce_hysteresis_and_return(self):
        self.p = Pilot(reference, profiles())
        self.step((0.05, 0, 0), 161)
        self.assertEqual(self.p.axis, STOCK)
        anchor = self.o[41:].copy()
        np.testing.assert_array_equal(self.step((0.05, 0, 0)), anchor)
        self.assertEqual(self.p.axis, FORWARD)
        self.step((0.092, 0, 0), 34)
        self.assertEqual(self.p.axis, FORWARD)
        anchor = self.o[41:].copy()
        np.testing.assert_array_equal(self.step((0.24, 0, 0)), anchor)
        self.assertEqual(self.p.axis, STOCK)
        self.step((0.24, 0, 0), RETURN - 1)
        target = reference(self.o)
        np.testing.assert_array_equal(self.step((0.24, 0, 0)), target)

    def test_one_tick_cannot_start_or_switch_a_gait(self):
        self.step((0, 0.05, 0))
        self.step((0, 0, 0.05))
        self.assertEqual(self.p.axis, STOCK)
        self.step((0, 0, 0.05), 30)
        self.assertEqual(self.p.axis, TURN)
        self.step((0, 0.05, 0))
        self.assertEqual(self.p.axis, TURN)
        self.step((0, 0.05, 0))
        self.assertEqual(self.p.axis, SIDE)
        self.assertIsNone(self.p.entry)
        self.step((0, 0, 0))
        self.assertEqual(self.p.axis, HOLD)
        self.step((0, 0, 0), 20)
        np.testing.assert_allclose((self.o[41:][Q] * SCALE + NOM)[3::4], 0.0, atol=1e-8)

    def test_high_rate_or_large_tilt_exits_to_stock(self):
        for key, value, normal in ((0, 0.7, 0.0), (5, -0.98, -1.0)):
            self.step((0, 0.05, 0), 30)
            self.assertEqual(self.p.axis, SIDE)
            self.o[key] = value
            self.step((0, 0.05, 0))
            self.assertEqual(self.p.axis, STOCK)
            self.o[key] = normal
            self.step((0.0, 0.0, 0.0), RETURN + 1)

    def test_bad_observation_does_not_advance(self):
        for o in (np.zeros(58), np.zeros((1, 57)), np.full(57, np.inf), np.full(57, np.nan)):
            with self.assertRaises(ValueError):
                self.p(o)
        self.assertEqual(self.p.ticks, 200)

    def test_profile_order(self):
        with self.assertRaises(ValueError):
            profiles("dusk2", "load1")

    def test_no_feedback_before_five_complete_cycles(self):
        self.step((0, 0.05, 0), 71)
        np.testing.assert_array_equal(self.p.trim, np.zeros(2))
        self.assertEqual(self.p.count, 70)
        self.step((0, 0.05, 0), 150)
        self.assertTrue(np.all(self.p.trim >= [-0.012, -0.023]))
        self.assertTrue(np.all(self.p.trim <= [0.012, 0.028]))
        self.assertLessEqual(abs(self.p.adjust), 0.06)

    def test_turn_residual_is_present_and_read_only(self):
        self.assertEqual(self.p.add_turn.shape, (14, 16))
        self.assertTrue(np.isfinite(self.p.add_turn).all())
        self.assertGreater(float(np.abs(self.p.add_turn).max()), 0)
        self.assertFalse(self.p.add_turn.flags.writeable)

    def test_steady_turn_continues_across_exit(self):
        self.step((0, 0, 0.05), 70)
        self.assertEqual(self.p.axis, TURN)
        old = self.p.phase
        self.step((0, 0, 0))
        self.assertEqual(self.p.axis, HOLD)
        self.assertEqual(self.p.depart[3], TURN)
        self.assertEqual(self.p.depart[1], old + self.p.offsets[TURN])
        self.step((0, 0, 0), 20)
        self.assertIsNone(self.p.depart)

    def test_precomputed_cpp_matches_coefficients(self):
        src = emit(("load1", "dusk2"), self.p.duration, self.p.offsets)
        self.assertEqual(src, Path("tuning.hpp").read_text(encoding="ascii"))


if __name__ == "__main__":
    unittest.main()
