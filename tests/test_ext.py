import itertools
import os
import tempfile
import unittest

import numpy as np

from cfmp import geometry
from ext import movingai, rz_bench


class RzBench(unittest.TestCase):
    def tearDown(self):
        rz_bench.install(0.6)          # leave the frozen model installed for the other tests

    def test_tables_at_frozen_rz_equal_frozen(self):
        vertex, step, reach, hover = rz_bench.tables(0.6)
        v0, s0, r0, _ = rz_bench.FROZEN
        self.assertEqual(reach, r0)
        self.assertTrue((vertex == v0).all() and (step == s0).all())

    def test_install_order_does_not_matter(self):
        for rz in (0.4, 0.8, 0.6, 0.4, 0.6):       # a reused worker sees r_z values in any order
            rz_bench.install(rz)
        self.assertEqual(tuple(geometry.REACH), rz_bench.FROZEN[2])

    def test_larger_rz_gives_larger_reach_and_more_conflicts(self):
        _, s4, r4, h4 = rz_bench.tables(0.4)
        _, s8, r8, h8 = rz_bench.tables(0.8)
        self.assertLess(r4[2], r8[2])
        self.assertLess(h4, h8)

    def test_verify_uses_requested_rz(self):
        free = np.ones((4, 4, 8), bool)
        starts = [(0, 0, 0), (0, 0, 2)]              # two hovering drones 1.0 m apart in a column
        paths = [[(0, 0, 0)] * 2, [(0, 0, 2)] * 2]   # separated iff 1.0 >= 2 * r_z, i.e. r_z <= 0.5
        self.assertEqual(rz_bench.make_verify(0.4)(free, starts, starts, paths), [])
        self.assertTrue(rz_bench.make_verify(0.6)(free, starts, starts, paths))
        self.assertTrue(rz_bench.make_verify(0.8)(free, starts, starts, paths))


class PointModel(unittest.TestCase):
    def tearDown(self):
        rz_bench.install(0.6)          # back to the frozen drone model (both radii)

    def test_point_model_reports_exactly_vertex_and_swap_conflicts(self):
        rz_bench.install(movingai.POINT_R, movingai.POINT_R)
        k = np.array(geometry.REACH)
        planar = [a for a, m in enumerate(geometry.ACTIONS) if m[2] == 0]
        for dx, dy in itertools.product(range(-4, 5), repeat=2):
            d0 = np.array([dx, dy, 0])
            for ai, aj in itertools.product(planar, repeat=2):
                mi, mj = np.array(geometry.ACTIONS[ai]), np.array(geometry.ACTIONS[aj])
                swap = mi.any() and (mj == -mi).all() and (d0 == -mi).all()
                standard = not d0.any() or not (d0 + mi - mj).any() or swap
                inside = (np.abs(d0) <= k).all()
                ours = bool(geometry.STEP[tuple(d0 + k) + (ai, aj)]) if inside else False
                self.assertEqual(ours, bool(standard), (dx, dy, ai, aj))

    def test_frozen_model_is_restored(self):
        rz_bench.install(movingai.POINT_R, movingai.POINT_R)
        rz_bench.install(0.6)
        self.assertEqual((geometry.R, geometry.RZ), (rz_bench.FROZEN_R, 0.6))
        self.assertTrue((geometry.STEP == rz_bench.FROZEN[1]).all())


class MovingAIFiles(unittest.TestCase):
    def test_parse_map_and_scenario(self):
        with tempfile.TemporaryDirectory() as tmp:
            with open(os.path.join(tmp, "m.map"), "w") as f:
                f.write("type octile\nheight 2\nwidth 3\nmap\n.@.\n...\n")
            with open(os.path.join(tmp, "m.scen"), "w") as f:
                f.write("version 1\n0\tm.map\t3\t2\t0\t0\t2\t1\t3.0\n0\tm.map\t3\t2\t2\t0\t0\t1\t3.0\n")
            free = movingai.load_map(os.path.join(tmp, "m.map"))
            self.assertEqual(free.shape, (3, 2, 1))
            self.assertFalse(free[1, 0, 0])                      # the '@' at row 0, column 1
            self.assertTrue(free[1, 1, 0] and free[0, 0, 0])
            starts, goals = movingai.load_scen(os.path.join(tmp, "m.scen"), 2)
            self.assertEqual(starts, [(0, 0, 0), (2, 0, 0)])
            self.assertEqual(goals, [(2, 1, 0), (0, 1, 0)])


if __name__ == "__main__":
    unittest.main()
