"""Safety envelope of the CP-CBS conflict model for a real 7-inch quadrotor (analysis only, no hardware).

    python -m feasibility.envelope            # from the repository root

Uses the frozen model of cfmp/geometry.py (H=0.5 m, R=0.2 m, RZ=0.6 m) unchanged, re-implements its
lookup tables with parametric radii (and checks that the re-implementation reproduces the frozen
tables exactly at R=0.2, RZ=0.6), and then asks three questions:
  1. How does the conflict neighbourhood change if the drone radius is that of a 7-inch quad?
  2. Do plans that the frozen model accepts stay separated if the drones are actually larger?
  3. What voxel size keeps the frozen tables valid (scale the grid instead of the model)?
Nothing here arms, flies or talks to a vehicle.
"""
import itertools
import math
import random
import time

import numpy as np

from cfmp import geometry as geo
from cfmp import world
from cfmp.planners import Problem, cp_cbs
from cfmp.search import Grid, Timeout

INCH = 0.0254
WHEELBASE_7IN = 0.295          # Mark4 7-inch motor-to-motor diagonal (GEPRC spec page), m
PROP_7IN = 7 * INCH            # HQProp 7x3.5x3 diameter, m
MARGIN = 0.08                  # the paper's safety margin, m


def min_sep_sq(d0, d1, r, rz):
    inv = np.array([1 / r, 1 / r, 1 / rz])
    s0 = np.asarray(d0, float) * inv
    sd = np.asarray(d1, float) * inv - s0
    den = sd @ sd
    a = 0.0 if den == 0 else min(1.0, max(0.0, -(s0 @ sd) / den))
    s = s0 + a * sd
    return float(s @ s)


def tables(r, rz, h=geo.H, reach=(4, 4, 6)):
    """VERTEX and STEP tables as in cfmp/geometry.py, for radii r, rz and voxel h, over a larger reach."""
    shape = tuple(2 * k + 1 for k in reach)
    vertex, step = np.zeros(shape, bool), np.zeros(shape + (7, 7), bool)
    moves = np.array(geo.ACTIONS, float) * h
    for off in itertools.product(*(range(-k, k + 1) for k in reach)):
        idx = tuple(np.add(off, reach))
        d0 = np.array(off, float) * h
        vertex[idx] = min_sep_sq(d0, d0, r, rz) < 4
        for ai, aj in itertools.product(range(7), repeat=2):
            step[idx + (ai, aj)] = min_sep_sq(d0, d0 + moves[ai] - moves[aj], r, rz) < 4
    return vertex, step, reach


def needed_reach(step, reach):
    offs = np.argwhere(step.any(axis=(3, 4))) - np.array(reach)
    return tuple(int(np.abs(offs[:, k]).max()) for k in range(3))


def check_consistency():
    v, s, reach = tables(geo.R, geo.RZ, reach=geo.REACH)
    return bool((v == geo.VERTEX).all() and (s == geo.STEP).all())


def violations(paths_xyz, r, rz, h=geo.H):
    """Pair-steps whose exact minimum separation (Eq. 2) is violated for radii r, rz (all pairs)."""
    T = max(map(len, paths_xyz))
    P = np.array([p + [p[-1]] * (T - len(p)) for p in paths_xyz], float) * h
    n, bad, pairs = len(P), 0, set()
    for i in range(n):
        for j in range(i + 1, n):
            d = P[i] - P[j]
            # quick reject: never within the bounding box of the ellipsoid sum
            near = (np.abs(d[:, 0]) < 2 * r + h) & (np.abs(d[:, 1]) < 2 * r + h) & (np.abs(d[:, 2]) < 2 * rz + h)
            for t in np.flatnonzero(near[:-1] | near[1:]):
                if t + 1 < T and min_sep_sq(d[t], d[t + 1], r, rz) < 4:
                    bad += 1
                    pairs.add((i, j))
    return bad, len(pairs)


def obstacle_hits(free, paths_xyz, r, h=geo.H):
    """Moves whose body ball of radius r comes closer than r to an occupied voxel (sampled along the move)."""
    occ = ~free
    hits = 0
    shape = np.array(free.shape)
    for p in paths_xyz:
        for a, b in zip(p, p[1:]):
            hit = False
            for alpha in np.linspace(0, 1, 5):
                c = (np.array(a) + alpha * (np.array(b) - np.array(a)) + 0.5) * h      # centre in metres
                lo = np.maximum(np.floor((c - r) / h).astype(int), 0)
                hi = np.minimum(np.floor((c + r) / h).astype(int), shape - 1)
                for v in itertools.product(*(range(l, u + 1) for l, u in zip(lo, hi))):
                    if occ[v]:
                        q = np.clip(c, np.array(v) * h, (np.array(v) + 1) * h)      # nearest point of the voxel box
                        if np.linalg.norm(c - q) < r - 1e-9:
                            hit = True
                            break
                if hit:
                    break
            hits += hit
    return hits


def main():
    t0 = time.time()
    print("Frozen model: H=%.2f m, R=%.2f m, RZ=%.2f m; parametric tables reproduce geometry.VERTEX/STEP: %s"
          % (geo.H, geo.R, geo.RZ, check_consistency()))
    r7 = WHEELBASE_7IN / 2 + PROP_7IN / 2
    print(f"7-inch Mark4: wheelbase {WHEELBASE_7IN:.3f} m, prop {PROP_7IN:.4f} m -> tip radius "
          f"{r7:.4f} m; with the paper's {MARGIN:.2f} m margin {r7 + MARGIN:.4f} m")
    cases = [("paper model", geo.R, geo.RZ), ("7-inch, no margin", r7, 3 * r7),
             ("7-inch + margin", r7 + MARGIN, 3 * (r7 + MARGIN)),
             ("7-inch + margin, rz kept 0.6", r7 + MARGIN, geo.RZ)]
    print("\ncase                             r(m)   rz(m)  r<h/2  2r<h  hover-conflict offsets  conflicting (offset,ai,aj)  reach needed (frozen = (2,2,4))")
    for name, r, rz in cases:
        v, s, reach = tables(r, rz)
        print(f"{name:<32} {r:.3f}  {rz:.3f}  {str(r < geo.H / 2):<5}  {str(2 * r < geo.H):<5} "
              f"{int(v.sum()):>10}            {int(s.sum()):>10}               {needed_reach(s, reach)}")
    # largest radius for which the frozen tables are still exact (the grid hides any radius below it)
    fv, fs, _ = tables(geo.R, geo.RZ)
    for label, rz_of in (("rz = 3 r", lambda r: 3 * r), ("rz = 0.6 m fixed", lambda r: geo.RZ)):
        lo, hi = geo.R, 0.5
        for _ in range(30):
            mid = (lo + hi) / 2
            v, s_, _ = tables(mid, rz_of(mid))
            lo, hi = (mid, hi) if (v == fv).all() and (s_ == fs).all() else (lo, mid)
        print(f"Largest r with tables identical to the frozen ones ({label}): {lo:.4f} m"
              f" -> real margin left for a 7-inch tip radius: {lo - r7:.4f} m (paper assumes {MARGIN:.2f} m)")
    print("\nVoxel size that keeps the frozen tables (same r/h and rz/h ratios): h = 0.5 * r / 0.2")
    for name, r, rz in cases[1:3]:
        h = geo.H * r / geo.R
        print(f"  {name:<20} r={r:.3f} m -> h={h:.3f} m, rz={geo.RZ * h / geo.H:.3f} m; at dt=0.5 s the speed is {h / geo.DT:.2f} m/s;"
              f" the 30x30x10 m box becomes {math.floor(30 / h)}x{math.floor(30 / h)}x{math.floor(10 / h)} voxels")
    # GNSS: the margin has to absorb the position error of both drones
    for label, cep in (("u-blox NEO-M8N autonomous, 2.5 m CEP (datasheet)", 2.5),
                       ("RTK at 0.01 m CEP (order of magnitude of F9P class)", 0.01)):
        r95 = 2.0789 * cep / 1.1774      # circular Gaussian: R95 = sigma*sqrt(-2 ln 0.05), CEP = 1.1774 sigma
        r_eff = r7 + MARGIN + r95
        print(f"  {label}: 95 % horizontal radius {r95:.2f} m; effective r = {r_eff:.2f} m -> h = {geo.H * r_eff / geo.R:.2f} m")
    # timing: the separation guarantee assumes every drone is where the plan says at every instant
    print("\nTiming slip: along-track displacement = speed x slip (the plan moves one voxel per 0.5 s step)")
    for h in (geo.H, geo.H * (r7 + MARGIN) / geo.R):
        v = h / geo.DT
        print(f"  voxel {h:.3f} m, speed {v:.2f} m/s: " + ", ".join(f"slip {d:.2f} s -> {v * d:.3f} m ({100 * v * d / h:.0f} % of a voxel)"
                                                             for d in (0.05, 0.1, 0.25)))
    # empirical: plans valid under the frozen model, checked with larger drones
    print("\nPlans from CP-CBS (k=8, B=1000, 30 s) under the frozen model, re-checked with larger radii (all pairs, exact Eq. 2):")
    print("  map            N  seed  solved  pair-steps / pairs in conflict for: 7in (r=%.3f, rz=%.3f) | 7in+margin (r=%.3f, rz=%.3f) | obstacle-touching steps 7in / 7in+margin"
          % (r7, 3 * r7, r7 + MARGIN, 3 * (r7 + MARGIN)))
    tot = {"moves": 0, "a": 0, "b": 0, "oa": 0, "ob": 0, "pairs_a": 0, "pairs_b": 0, "plans": 0}
    for family, density in (("random", 0.2), ("urban", 0.2), ("warehouse", 0.2)):
        for seed in range(3):
            for n in (16, 32):
                free = world.make_map(family, density, np.random.default_rng(seed))
                inst = world.sample_instance(free, n, np.random.default_rng(10_000 + seed), 10)
                grid = Grid(inst.free)
                try:
                    prob = Problem(grid, inst.starts, inst.goals, time.monotonic() + 30)
                    res = cp_cbs(prob, 8, 1000, random.Random(seed))
                except Timeout:
                    print(f"  {family}-20  {n:>4}  {seed:>4}  timeout")
                    continue
                xyz = [[grid.xyz(v) for v in p] for p in res.paths]
                a, pa = violations(xyz, r7, 3 * r7)
                b, pb = violations(xyz, r7 + MARGIN, 3 * (r7 + MARGIN))
                oa, ob = obstacle_hits(inst.free, xyz, r7), obstacle_hits(inst.free, xyz, r7 + MARGIN)
                moves = sum(len(p) - 1 for p in xyz)
                tot = {k: tot[k] + x for k, x in zip(tot, (moves, a, b, oa, ob, pa, pb, 1))}
                print(f"  {family}-20 {n:>5}  {seed:>4}  yes     {a:>5} / {pa:<4}                  {b:>5} / {pb:<4}"
                      f"                          {oa:>5} / {ob:<5} of {moves} steps")
    print(f"  total over {tot['plans']} plans: {tot['a']} / {tot['b']} pair-steps in conflict ({tot['pairs_a']} / {tot['pairs_b']} drone pairs);"
          f" obstacle-touching steps (incl. waits) {tot['oa']} / {tot['ob']} of {tot['moves']}")
    print(f"(runtime {time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
