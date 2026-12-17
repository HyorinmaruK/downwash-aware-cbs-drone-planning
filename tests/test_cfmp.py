"""Unit tests: python -m unittest discover -s tests"""
import itertools
import random
import unittest

import numpy as np

from cfmp import geometry as geo
from cfmp import world
from cfmp.planners import Problem, cbs, cp_cbs, ecbs, eecbs, eecbs_full, pp
from cfmp.search import Grid, astar, focal_search
from cfmp.verify import verify


class Geometry(unittest.TestCase):
    def test_hovering_drones_conflict_only_in_one_column(self):
        offsets = {tuple(o) for o in np.argwhere(geo.VERTEX) - np.array(geo.REACH)}
        self.assertEqual(offsets, {(0, 0, dz) for dz in range(-2, 3)})

    def test_no_conflict_starts_outside_reach(self):
        for off in itertools.product(range(-4, 5), range(-4, 5), range(-7, 8)):
            if all(abs(o) <= k for o, k in zip(off, geo.REACH)):
                continue
            d0 = np.array(off, float) * geo.H
            for a, b in itertools.product(geo.ACTIONS, repeat=2):
                d1 = d0 + (np.array(a) - np.array(b)) * geo.H
                self.assertGreaterEqual(geo.min_sep_sq(d0, d1), 4)

    def test_closed_form_matches_dense_sampling(self):
        rng = np.random.default_rng(0)
        alpha = np.linspace(0, 1, 2001)[:, None]
        for d0, d1 in rng.uniform(-1.5, 1.5, (300, 2, 3)):
            sampled = (((d0 + alpha * (d1 - d0)) / [geo.R, geo.R, geo.RZ]) ** 2).sum(1).min()
            exact = geo.min_sep_sq(d0, d1)
            self.assertLessEqual(exact, sampled + 1e-12)
            self.assertAlmostEqual(exact, sampled, delta=1e-3)

    def test_right_angle_following_conflicts(self):
        # i leaves northwards while j enters i's voxel from the east: 0.35 m apart mid-step
        self.assertTrue(geo.STEP[(-1 + 2, 0 + 2, 0 + 4, 3, 2)])
        self.assertFalse(geo.STEP[(-1 + 2, 0 + 2, 0 + 4, 2, 2)])    # straight following is safe


class Search(unittest.TestCase):
    def test_shortest_path_and_vertex_constraint(self):
        free = np.ones((8, 8, 6), bool)
        grid = Grid(free)
        s, g = grid.index((0, 0, 0)), grid.index((5, 0, 0))
        dist = world.distances(free, (5, 0, 0)).ravel().tolist()
        p = astar(grid, s, g, dist)
        self.assertEqual(len(p) - 1, 5)
        # the straight line is the only shortest path, so forbidding its voxel at t=2 costs one step
        q = astar(grid, s, g, dist, vcons=frozenset({2 * grid.nv + p[2]}))
        self.assertEqual(len(q) - 1, 6)
        self.assertNotEqual(q[2], p[2])

    def test_focal_search_is_bounded(self):
        free = np.ones((8, 8, 6), bool)
        grid = Grid(free)
        s, g = grid.index((0, 0, 0)), grid.index((5, 3, 2))
        dist = world.distances(free, (5, 3, 2)).ravel().tolist()
        p, f_min = focal_search(grid, s, g, dist, 1.5, vcons=frozenset({2 * grid.nv + grid.index((2, 0, 0))}))
        self.assertLessEqual(f_min, 10)                  # lower bound <= optimal cost (10)
        self.assertLessEqual(len(p) - 1, 1.5 * f_min)


class GridActions(unittest.TestCase):
    def test_moves_are_recovered_on_one_layer_and_3d_grids(self):
        for shape in ((4, 4, 1), (4, 4, 3)):
            grid = Grid(np.ones(shape, bool))
            for v in range(grid.nv):
                for a, w in grid.succ[v]:
                    self.assertEqual(grid.action(v, w), a, (shape, v, w))


class Planners(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(1)
        free = world.make_map("random", 0.15, rng, shape=(14, 14, 8))
        cls.inst = world.sample_instance(free, 8, rng, min_dist=6)
        cls.grid = Grid(cls.inst.free)
        cls.prob = Problem(cls.grid, cls.inst.starts, cls.inst.goals)

    def errors(self, paths):
        return verify(self.inst.free, self.inst.starts, self.inst.goals,
                      [[self.grid.xyz(v) for v in p] for p in paths])

    def test_instance_needs_planning(self):
        self.assertGreater(self.prob.conflicts(self.prob.init)[0].sum(), 0)

    def test_plans_are_valid_and_cbs_is_cheapest(self):
        soc = lambda paths: sum(len(p) - 1 for p in paths)
        found, _ = cbs(self.prob, range(self.prob.n))
        best = [found[i] for i in range(self.prob.n)]
        self.assertEqual(self.errors(best), [])
        for res in (pp(self.prob, self.prob.fixed_order(), random.Random(0)),
                    cp_cbs(self.prob, 4, 1000, random.Random(0))):
            self.assertEqual(self.errors(res.paths), [])
            self.assertGreaterEqual(soc(res.paths), soc(best))

    def test_ecbs_is_bounded_suboptimal(self):
        best, _ = cbs(self.prob, range(self.prob.n))
        optimum = sum(len(p) - 1 for p in best.values())
        paths, _, lb = ecbs(self.prob, 1.2)
        plan = [paths[i] for i in range(self.prob.n)]
        self.assertEqual(self.errors(plan), [])
        self.assertLessEqual(sum(len(p) - 1 for p in plan), 1.2 * optimum)
        self.assertLessEqual(lb, optimum)

    def test_eecbs_is_bounded_suboptimal(self):
        best, _ = cbs(self.prob, range(self.prob.n))
        optimum = sum(len(p) - 1 for p in best.values())
        for w in (1.0, 1.2, 1.5):
            paths, _, lb = eecbs(self.prob, w)
            plan = [paths[i] for i in range(self.prob.n)]
            self.assertEqual(self.errors(plan), [])
            self.assertLessEqual(sum(len(p) - 1 for p in plan), w * optimum + 1e-9)
            self.assertLessEqual(lb, optimum)

    def test_eecbs_full_is_bounded_suboptimal(self):
        best, _ = cbs(self.prob, range(self.prob.n))
        optimum = sum(len(p) - 1 for p in best.values())
        for w in (1.0, 1.05, 1.2, 1.5):
            paths, _, lb = eecbs_full(self.prob, w)
            plan = [paths[i] for i in range(self.prob.n)]
            self.assertEqual(self.errors(plan), [])
            self.assertLessEqual(sum(len(p) - 1 for p in plan), w * lb + 1e-9)
            self.assertLessEqual(lb, optimum)
            self.assertLessEqual(sum(len(p) - 1 for p in plan), w * optimum + 1e-9)
        self.assertEqual(sum(len(p) - 1 for p in eecbs_full(self.prob, 1.0)[0].values()), optimum)

    def test_proposition_2_lower_bound(self):
        best, _ = cbs(self.prob, range(self.prob.n))
        optimum = sum(len(p) - 1 for p in best.values())
        for kmax in (1, 2, 4):
            res = cp_cbs(self.prob, kmax, 1000, random.Random(0))
            self.assertLessEqual(sum(self.prob.d0), res.lower_bound)
            self.assertLessEqual(res.lower_bound, optimum)
            self.assertLessEqual(optimum, sum(len(p) - 1 for p in res.paths))

    def test_pp_conflicts_decompose_into_initial_and_induced(self):
        """For one complete PP attempt, resolved conflicts = N0 + conflicts its replans induce."""
        prob = Problem(self.grid, self.inst.starts, self.inst.goals)
        prob.instrument = True
        n0 = int(prob.conflicts(prob.init)[0].sum()) // 2
        res = pp(prob, prob.fixed_order())
        self.assertIsNotNone(res.paths)
        self.assertEqual(res.resolved, n0 + res.induced)

    def test_proposition_1(self):
        # (b) with kappa_max = 1, CP-CBS returns the plan of PP-RR for the same random orders
        self.assertEqual(cp_cbs(self.prob, 1, 1000, random.Random(3)).paths,
                         pp(self.prob, self.prob.fixed_order(), random.Random(3)).paths)
        # (c) with kappa_max = N and no budget, CP-CBS reaches the optimal sum of costs of CBS
        found, _ = cbs(self.prob, range(self.prob.n))
        plan = cp_cbs(self.prob, self.prob.n, None, random.Random(0)).paths
        self.assertEqual(sum(len(p) - 1 for p in plan), sum(len(p) - 1 for p in found.values()))


class Verifier(unittest.TestCase):
    def test_rejects_downwash_and_accepts_parallel_flight(self):
        free = np.ones((4, 4, 8), bool)
        stacked = [[(1, 1, 1), (1, 1, 1)], [(1, 1, 4), (1, 1, 3)]]   # ends 1.0 m above the other
        self.assertTrue(verify(free, [(1, 1, 1), (1, 1, 4)], [(1, 1, 1), (1, 1, 3)], stacked))
        parallel = [[(0, 0, 0), (0, 1, 0)], [(1, 0, 0), (1, 1, 0)]]  # 0.5 m apart side by side
        self.assertEqual(verify(free, [(0, 0, 0), (1, 0, 0)], [(0, 1, 0), (1, 1, 0)], parallel), [])


if __name__ == "__main__":
    unittest.main()
