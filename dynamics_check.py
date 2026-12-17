"""Simulated-dynamics sanity check (analysis only; no hardware, no MAVLink).

The discrete plans are voxel sequences flown at constant speed with instantaneous turns. Here each
drone is a point-mass (double integrator) with a speed limit and an acceleration limit, as for a 7-inch
quadrotor, that tracks its planned position with a critically damped PD law of bandwidth w (rad/s):
    a = clip(w^2 (p_ref - p) + 2 w (v_ref - v), a_max),  |v| <= v_max.
The resulting continuous trajectories are checked, with the same closed-form ellipsoid test as the
planners (exact for motion that is linear between simulation samples, dt = 0.02 s), against
 (1) drone-drone separation ||E^-1 (p_i - p_j)|| >= 2, and
 (2) obstacle clearance: the body ball of radius r must stay out of every occupied voxel.
Every number printed is computed here. Usage: python dynamics_check.py [--n 64 128] [--seeds 3]
"""
import argparse
import random
import time

import numpy as np

from cfmp import bench, world
from cfmp.geometry import DT, H, R, RZ
from cfmp.planners import Problem
from cfmp.search import Grid, Timeout

SIM_DT = 0.02
A_MAX = 6.0      # m/s^2, conservative for a 7-inch quad (hover-referenced horizontal/vertical acceleration)
V_MAX = 3.0      # m/s, above the 1 m/s plan speed, so it never binds the nominal motion
E_INV = np.array([1 / R, 1 / R, 1 / RZ])


def reference(paths, stretch=1.0):
    """Planned positions p_ref(t) and velocities at SIM_DT, for all drones, as (T, N, 3) arrays."""
    T = max(len(p) for p in paths)
    X = np.stack([np.vstack([np.array(p, float), np.repeat(np.array(p[-1:], float), T - len(p), 0)]) for p in paths])
    X = X * H                                              # (N, T, 3) voxel centers (consistent offset)
    steps = int(round(DT * stretch / SIM_DT))
    ts = np.arange(0, (T - 1) * steps + 1) / steps         # time in plan steps (stretched by `stretch`)
    k = np.minimum(ts.astype(int), T - 2); a = (ts - k)[None, :, None]
    P = (1 - a) * X[:, k] + a * X[:, k + 1]
    V = (X[:, k + 1] - X[:, k]) / (DT * stretch)
    return P.transpose(1, 0, 2), V.transpose(1, 0, 2)


def reference_trapezoid(paths, stretch=1.0):
    """Stop-and-go reference: in every plan step all drones move along their planned segment with the same
    rest-to-rest trapezoidal profile sigma(tau) (accelerate for 1/3 of the step, coast, decelerate), so
    peak speed is 1.5 h / (DT stretch) and peak acceleration 4.5 h / (DT stretch)^2. Because sigma is
    shared, the relative positions within a step are those of the linear plan, which the planner's
    exact step test certifies. Returns positions, velocities and accelerations as (T, N, 3) arrays."""
    T = max(len(p) for p in paths)
    X = np.stack([np.vstack([np.array(p, float), np.repeat(np.array(p[-1:], float), T - len(p), 0)]) for p in paths])
    X = X * H
    Ts = DT * stretch
    steps = int(round(Ts / SIM_DT))
    ts = np.arange(0, (T - 1) * steps + 1) / steps
    k = np.minimum(ts.astype(int), T - 2); tau = ts - k
    sig = np.where(tau < 1 / 3, 2.25 * tau ** 2, np.where(tau < 2 / 3, 0.25 + 1.5 * (tau - 1 / 3), 1 - 2.25 * (1 - tau) ** 2))
    dsig = np.where(tau < 1 / 3, 4.5 * tau, np.where(tau < 2 / 3, 1.5, 4.5 * (1 - tau)))
    ddsig = np.where(tau < 1 / 3, 4.5, np.where(tau < 2 / 3, 0.0, -4.5))
    D = X[:, k + 1] - X[:, k]
    P = X[:, k] + sig[None, :, None] * D
    V = D * dsig[None, :, None] / Ts
    A = D * ddsig[None, :, None] / Ts ** 2
    return P.transpose(1, 0, 2), V.transpose(1, 0, 2), A.transpose(1, 0, 2)


_REFINED = {}


def reference_refined(paths, stretch=1.0):
    """Reference from the trajectory layer (cfmp/trajectory.py): every drone follows its planned segments
    with the certified C2 quintic scalings, at full speed through straight waypoints and stopping at turns
    and waits. Returns positions, velocities and accelerations as (T, N, 3) arrays at SIM_DT."""
    from numpy.polynomial import polynomial as poly
    from cfmp import geometry, trajectory
    T = max(len(p) for p in paths)
    Xv = np.stack([np.vstack([np.array(p), np.repeat(np.array(p[-1:]), T - len(p), 0)]) for p in paths])
    if _REFINED.get("paths") is not paths:                         # the scalings do not depend on the stretch
        _REFINED.update(paths=paths, sigma=trajectory.refine(Xv.astype(np.int16), geometry.R, geometry.RZ)[0])
    sigma = _REFINED["sigma"]
    X = Xv * H
    Ts = DT * stretch
    steps = int(round(Ts / SIM_DT))
    ts = np.arange(0, (T - 1) * steps + 1) / steps
    k = np.minimum(ts.astype(int), T - 2); tau = ts - k
    prof = 2 * sigma[:, k] + sigma[:, k + 1]                       # (N, len(ts))
    s, ds, dds = (np.array([poly.polyval(tau, poly.polyder(c, m)) for c in trajectory.COEF]) for m in (0, 1, 2))
    cols = np.arange(len(ts))[None, :]
    D = X[:, k + 1] - X[:, k]
    P = X[:, k] + s[prof, cols][:, :, None] * D
    V = D * ds[prof, cols][:, :, None] / Ts
    A = D * dds[prof, cols][:, :, None] / Ts ** 2
    return P.transpose(1, 0, 2), V.transpose(1, 0, 2), A.transpose(1, 0, 2)


def simulate(P, V, w, A=None):
    """Track the reference with the PD law (plus acceleration feedforward A if given), limits and the
    given bandwidth; returns positions (T, N, 3)."""
    p, v = P[0].copy(), np.zeros_like(P[0]); out = [p.copy()]
    for t in range(1, len(P)):
        a = w * w * (P[t] - p) + 2 * w * (V[t] - v) + (A[t] if A is not None else 0)
        n = np.linalg.norm(a, axis=1, keepdims=True); a = a * np.minimum(1, A_MAX / np.maximum(n, 1e-9))
        v = v + a * SIM_DT
        n = np.linalg.norm(v, axis=1, keepdims=True); v = v * np.minimum(1, V_MAX / np.maximum(n, 1e-9))
        p = p + v * SIM_DT
        out.append(p.copy())
    return np.array(out)


def min_separation(Q):
    """Minimum over time and pairs of ||E^-1 d|| (>= 2 required), exact between samples; and violating pairs."""
    n = Q.shape[1]; iu = np.triu_indices(n, 1); worst, bad = np.inf, set()
    Y = Q * E_INV
    for t in range(len(Y) - 1):
        d0 = (Y[t][:, None] - Y[t][None])[iu]
        dd = (Y[t + 1][:, None] - Y[t + 1][None])[iu] - d0
        den = (dd * dd).sum(1); al = np.clip(-(d0 * dd).sum(1) / np.where(den > 0, den, 1), 0, 1)
        q = np.sqrt(((d0 + al[:, None] * dd) ** 2).sum(1))
        worst = min(worst, q.min())
        bad.update(map(int, np.flatnonzero(q < 2 - 1e-9)))
    return worst, len(bad)


def min_clearance(Q, free):
    """Smallest distance from any drone center to an occupied (or outside) voxel box over all samples, in m."""
    shape = np.array(free.shape); best = np.inf
    offs = np.array([(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)])
    X = Q.reshape(-1, 3)                                   # all samples of all drones at once
    idx = np.rint(X / H).astype(int)
    for o in offs:
        c = idx + o
        inside = (c >= 0).all(1) & (c < shape).all(1)
        occ = np.ones(len(c), bool); occ[inside] = ~free[tuple(c[inside].T)]
        if occ.any():
            d = np.linalg.norm(np.maximum(np.abs(X[occ] - c[occ] * H) - H / 2, 0), axis=1)
            best = min(best, d.min())
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, nargs="+", default=[64, 128])
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--cell", default="random:0.3")
    ap.add_argument("--cells", nargs="+", help="several cells, e.g. random:0.3 urban:0.3; overrides --cell")
    ap.add_argument("--stretch-max", type=float, help="instead of --stretch: smallest power-of-two stretch "
                    "at which both bandwidths keep separation and obstacle clearance (max --stretch-cap)")
    ap.add_argument("--stretch-cap", type=float, default=16.0)
    ap.add_argument("--planner", default="cpcbs8")
    ap.add_argument("--stretch", type=float, nargs="+", default=[1.0, 2.0])
    ap.add_argument("--bandwidths", type=float, nargs="+", default=[12.0, 8.0, 5.0, 3.0])
    ap.add_argument("--profiles", nargs="+", default=["linear"], choices=["linear", "trapezoid", "refined"],
                    help="trapezoid: stop-and-go rest-to-rest profile with acceleration feedforward")
    ap.add_argument("--bisect", type=float, help="with --stretch-max: after the power-of-two search, bisect "
                    "the needed stretch to this resolution (assumes violations vanish monotonically in stretch)")
    a = ap.parse_args()
    fam, dens = a.cell.split(":"); dens = float(dens)
    cfg = {**bench.DEFAULTS, "time_limit_s": 120}
    print(f"point-mass tracking, a_max={A_MAX} m/s^2, v_max={V_MAX} m/s, sim dt={SIM_DT} s, planner {a.planner}, "
          f"cells {' '.join(a.cells or [a.cell])}; r={R} m, r_z={RZ} m; margin to obstacles h/2-r={H / 2 - R:.2f} m")
    print("cell  N  seed stretch w(rad/s)  max_dev(m)  min_sep(>=2)  pairs_viol  min_clear(>=0.2)  ref_clear")
    total, done = len(a.cells or [a.cell]) * len(a.n) * a.seeds, 0
    for cellname in (a.cells or [a.cell]):
      fam, dens = cellname.split(":"); dens = float(dens)
      for n in a.n:
        for seed in range(a.seeds):
            print(f"instances done {done}/{total}", flush=True)
            done += 1
            free = world.make_map(fam, dens, np.random.default_rng(seed))
            inst = world.sample_instance(free, max(a.n), np.random.default_rng(10_000 + seed), 10)
            grid = Grid(inst.free)
            try:
                prob = Problem(grid, inst.starts[:n], inst.goals[:n], time.monotonic() + 120, cfg["horizon"])
                res = bench.solve(a.planner, prob, seed, cfg)
            except Timeout:
                res = None
            if res is None or res.paths is None:
                print(f"FAILED {fam}-{round(100 * dens)} N={n} seed={seed}", flush=True); continue
            paths = [[grid.xyz(v) for v in p] for p in res.paths]
            for prof in a.profiles:
              def trial(st, w):
                if prof == "trapezoid":
                    P, V, A = reference_trapezoid(paths, st)
                elif prof == "refined":
                    P, V, A = reference_refined(paths, st)
                else:
                    (P, V), A = reference(paths, st), None
                ref_clr = min_clearance(P, inst.free)
                Q = simulate(P, V, w, A)
                dev = np.linalg.norm(Q - P, axis=2).max()
                sep, bad = min_separation(Q)
                clr = min_clearance(Q, inst.free)
                print(f"{prof[:4]} {fam}-{round(100 * dens):<6}{n:<5}{seed:<4}{st:>6.3f} {w:>7.1f}  {dev:9.3f}  {sep:11.3f}  "
                      f"{bad:10d}  {clr:15.3f}  {ref_clr:9.3f}", flush=True)
                return bad == 0 and clr >= R - 1e-9
              if a.stretch_max is None:
                for st in a.stretch:
                    for w in a.bandwidths:
                        trial(st, w)
                continue
              st, lo = 1.0, None
              while st <= a.stretch_cap:
                  if all([trial(st, w) for w in a.bandwidths]):
                      break
                  lo, st = st, st * 2
              if st <= a.stretch_cap and lo is not None and a.bisect:
                  hi = st
                  while hi - lo > a.bisect + 1e-12:
                      mid = (lo + hi) / 2
                      if all([trial(mid, w) for w in a.bandwidths]):
                          hi = mid
                      else:
                          lo = mid
                  st = hi
              print(f"NEEDED {prof} {fam}-{round(100 * dens)} N={n} seed={seed} "
                    f"stretch={round(st, 4) if st <= a.stretch_cap else 'none<=cap'}", flush=True)
    print(f"instances done {total}/{total}", flush=True)


if __name__ == "__main__":
    main()
