"""Tests of the trajectory layer: python -m unittest discover -s tests"""
import itertools
import unittest

import numpy as np
from numpy.polynomial import polynomial as poly

from cfmp import geometry as geo
from cfmp import trajectory as tr
from cfmp import world
from cfmp.planners import Problem, cbs
from cfmp.search import Grid


def padded(paths):
    T = max(map(len, paths))
    return np.array([list(p) + [p[-1]] * (T - len(p)) for p in paths], np.int16)


def dense_min(P, sigma, r, rz, h=geo.H, samples=400):
    """Smallest ||E^-1 (p_i - p_j)|| over every pair and step, sampled densely: an independent check."""
    tau = np.linspace(0, 1, samples + 1)
    n, T1, _ = P.shape
    scale = h / np.array([r, r, rz])
    best = np.inf
    for t in range(T1 - 1):
        pos = np.stack([P[k, t] + poly.polyval(tau, tr.COEF[2 * sigma[k, t] + sigma[k, t + 1]])[:, None]
                        * (P[k, t + 1] - P[k, t]) for k in range(n)])          # (n, samples + 1, 3)
        for i, j in itertools.combinations(range(n), 2):
            best = min(best, np.linalg.norm((pos[i] - pos[j]) * scale, axis=1).min())
    return best


class Scalings(unittest.TestCase):
    def test_boundary_conditions_and_monotone(self):
        tau = np.linspace(0, 1, 20001)
        for k, (a, b) in enumerate([(0, 0), (0, 1), (1, 0), (1, 1)]):
            c = tr.COEF[k]
            d1, d2 = poly.polyder(c), poly.polyder(c, 2)
            self.assertAlmostEqual(poly.polyval(0, c), 0)
            self.assertAlmostEqual(poly.polyval(1, c), 1)
            self.assertAlmostEqual(poly.polyval(0, d1), a)
            self.assertAlmostEqual(poly.polyval(1, d1), b)
            self.assertAlmostEqual(poly.polyval(0, d2), 0)
            self.assertAlmostEqual(poly.polyval(1, d2), 0)
            self.assertGreaterEqual(poly.polyval(tau, d1).min(), -1e-12)           # never moves backwards
            self.assertAlmostEqual(np.abs(poly.polyval(tau, d1)).max(), tr.SPEED[k], places=6)
            self.assertAlmostEqual(np.abs(poly.polyval(tau, d2)).max(), tr.ACCEL[k], places=6)

    def test_full_speed_scaling_is_linear(self):
        tau = np.linspace(0, 1, 101)
        self.assertTrue(np.allclose(poly.polyval(tau, tr.COEF[3]), tau))

    def test_lower_bound_is_sound(self):
        """The certified bound never exceeds the true minimum over the step."""
        rng = np.random.default_rng(0)
        moves = np.array(geo.ACTIONS[1:], np.int16)
        scale = geo.H / np.array([geo.R, geo.R, geo.RZ])
        tau = np.linspace(0, 1, 20001)
        d0 = rng.integers(-3, 4, (400, 3)).astype(np.int16)
        mi, mj = moves[rng.integers(0, 6, 400)], moves[rng.integers(0, 6, 400)]
        pi, pj = rng.integers(0, 4, 400), rng.integers(0, 4, 400)
        low = tr.lower_bound(d0, mi, mj, pi, pj, scale)
        for k in range(400):
            si, sj = poly.polyval(tau, tr.COEF[pi[k]]), poly.polyval(tau, tr.COEF[pj[k]])
            true = np.linalg.norm((d0[k] + si[:, None] * mi[k] - sj[:, None] * mj[k]) * scale, axis=1).min()
            self.assertLessEqual(low[k], true + 1e-9)
            self.assertGreater(low[k], true - 0.2)                     # and it is not vacuous


class Refinement(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(1)
        free = world.make_map("random", 0.15, rng, shape=(14, 14, 8))
        cls.inst = world.sample_instance(free, 8, rng, min_dist=6)
        cls.grid = Grid(cls.inst.free)
        prob = Problem(cls.grid, cls.inst.starts, cls.inst.goals)
        paths, _ = cbs(prob, range(prob.n))
        cls.P = padded([[cls.grid.xyz(v) for v in paths[i]] for i in range(prob.n)])

    def test_refined_plan_is_certified_and_densely_separated(self):
        sigma, st = tr.refine(self.P, geo.R, geo.RZ)
        self.assertTrue(st["ok"])
        self.assertGreaterEqual(dense_min(self.P, sigma, geo.R, geo.RZ), 2 - 1e-9)

    def test_every_drone_stops_at_turns_waits_and_ends(self):
        sigma, _ = tr.refine(self.P, geo.R, geo.RZ)
        move = np.diff(self.P, axis=1)
        self.assertFalse(sigma[:, 0].any() or sigma[:, -1].any())
        for i, t in zip(*np.nonzero(sigma)):
            self.assertTrue((move[i, t - 1] == move[i, t]).all() and move[i, t].any())

    def test_stopping_everywhere_keeps_the_verified_relative_paths(self):
        sigma = np.zeros(self.P.shape[:2], bool)
        self.assertGreaterEqual(dense_min(self.P, sigma, geo.R, geo.RZ), 2 - 1e-9)

    def test_unseparated_plan_is_reported(self):
        P = np.array([[(1, 1, 1), (1, 1, 1)], [(1, 1, 4), (1, 1, 3)]], np.int16)   # ends 1.0 m above
        _, st = tr.refine(P, geo.R, geo.RZ)
        self.assertFalse(st["ok"])

    def test_dynamics_of_a_full_stop_step(self):
        P = np.array([[(0, 0, 0), (1, 0, 0)]], np.int16)
        _, st = tr.refine(P, geo.R, geo.RZ)
        self.assertAlmostEqual(st["vmax"], 1.875 * geo.H / geo.DT, places=3)
        self.assertAlmostEqual(st["amax"], 10 / 3 ** 0.5 * geo.H / geo.DT ** 2, places=3)
        self.assertAlmostEqual(st["stretch"], (st["amax"] / tr.A_LIMIT) ** 0.5, places=3)


if __name__ == "__main__":
    unittest.main()
