"""Downwash sensitivity: the benchmark of cfmp.bench with r_z in {0.4, 0.6, 0.8} m.

    python -m ext.rz_bench experiment-rz.json

The frozen model (cfmp/geometry.py, cfmp/verify.py) is not edited. Inside each worker
process this script rebuilds the conflict lookup tables for the requested r_z with the
same closed-form test (Eq. 2) and installs them in the modules that imported them, and
replaces the verifier used by the benchmark by a copy of cfmp.verify.verify whose only
difference is the r_z argument. At r_z = 0.6 the rebuilt tables are asserted to equal
the frozen ones, so the r_z = 0.6 runs are the frozen model. Output: one directory per
r_z under the configured out_dir, with the per-cell files of cfmp.bench (written and
flushed run by run, so partial results survive an interruption).
"""
import itertools
import json
import multiprocessing
import os
import sys

import numpy as np

from cfmp import bench, geometry, planners, search, world
from cfmp import verify as frozen_verify

# Snapshot of the frozen tables, taken at import before any patching (workers are reused across r_z values).
FROZEN = (geometry.VERTEX.copy(), geometry.STEP.copy(), tuple(geometry.REACH), geometry.RZ)
FROZEN_R = geometry.R


def tables(rz, r=None):
    """VERTEX, STEP, REACH and HOVER_DZ of geometry.py for vertical radius rz (and horizontal
    radius r, by default the frozen one): the closed-form test is evaluated over a generous
    neighbourhood and then cropped to the smallest neighbourhood that contains every
    conflicting start-of-step offset."""
    h, r = geometry.H, FROZEN_R if r is None else r
    big = (3, 3, int(np.ceil(2 * rz / h)) + 3)
    inv = np.array([1 / r, 1 / r, 1 / rz])
    moves = np.array(geometry.ACTIONS, float) * h

    def msq(d0, d1):
        s0, sd = d0 * inv, d1 * inv - d0 * inv
        den = sd @ sd
        a = 0.0 if den == 0 else min(1.0, max(0.0, -(s0 @ sd) / den))
        s = s0 + a * sd
        return float(s @ s)
    shape = tuple(2 * k + 1 for k in big)
    vertex, step = np.zeros(shape, bool), np.zeros(shape + (7, 7), bool)
    for off in itertools.product(*(range(-k, k + 1) for k in big)):
        idx = tuple(np.add(off, big))
        d0 = np.array(off, float) * h
        vertex[idx] = msq(d0, d0) < 4
        for ai, aj in itertools.product(range(7), repeat=2):
            step[idx + (ai, aj)] = msq(d0, d0 + moves[ai] - moves[aj]) < 4
    offs = np.argwhere(step.any(axis=(3, 4))) - np.array(big)
    reach = tuple(int(x) for x in np.abs(offs).max(0))
    assert all(rk < bk for rk, bk in zip(reach, big)), "neighbourhood too small"
    sub = tuple(slice(bk - rk, bk + rk + 1) for bk, rk in zip(big, reach))
    vertex, step = vertex[sub], step[sub]
    hover = np.argwhere(vertex) - np.array(reach)
    assert (hover[:, :2] == 0).all(), "hovering drones conflict only within one voxel column"
    return vertex, step, reach, int(np.abs(hover[:, 2]).max())


def make_verify(rz, r=None):
    r = FROZEN_R if r is None else r

    def verify(free, starts, goals, paths):
        old = frozen_verify.R, frozen_verify.RZ
        try:
            frozen_verify.R, frozen_verify.RZ = r, rz      # verify() reads the module constants at call time
            return frozen_verify.verify(free, starts, goals, paths)
        finally:
            frozen_verify.R, frozen_verify.RZ = old
    return verify


def install(rz, r=None):
    """Install the conflict model with radii (r, rz) in every module that uses it; geometry.R
    and geometry.RZ are what the trajectory layer reads."""
    vertex, step, reach, hover_dz = tables(rz, r)
    geometry.R, geometry.RZ = (FROZEN_R if r is None else r), rz
    if abs(rz - FROZEN[3]) < 1e-12 and (r is None or abs(r - FROZEN_R) < 1e-12):
        assert reach == FROZEN[2] and (vertex == FROZEN[0]).all() and (step == FROZEN[1]).all(), \
            "rebuilt tables differ from the frozen ones"
    geometry.VERTEX, geometry.STEP, geometry.REACH, geometry.HOVER_DZ = vertex, step, reach, hover_dz
    geometry._K = np.array(reach)
    search.STEP, search.REACH, search.HOVER_DZ = step, reach, hover_dz
    planners.VERTEX, planners.REACH = vertex, reach
    world.VERTEX, world.REACH = vertex, reach
    bench.verify = make_verify(rz, r)
    return reach, hover_dz


def run_cell(job):
    family, density, cfg, rz = job
    install(rz)
    cfg = {**cfg, "out_dir": os.path.join(cfg["out_dir"], f"rz{rz}")}
    rows = bench.run_cell((family, density, cfg))
    return [{**r, "rz": rz} for r in rows]


def main(path):
    cfg = {**bench.DEFAULTS, **json.load(open(path))}
    print("config " + json.dumps(cfg, sort_keys=True), flush=True)
    jobs = [(f, d, cfg, rz) for rz in cfg["rz"] for f in cfg["families"] for d in cfg["densities"]]
    for rz in cfg["rz"]:
        os.makedirs(os.path.join(cfg["out_dir"], f"rz{rz}"), exist_ok=True)
    rows = []
    with multiprocessing.get_context("spawn").Pool(min(cfg["jobs"], len(jobs))) as pool:
        for k, cell_rows in enumerate(pool.imap_unordered(run_cell, jobs), 1):
            rows += cell_rows
            print(f"cells done {k}/{len(jobs)}", flush=True)
    rows.sort(key=lambda r: (r["rz"], r["family"], r["density"], r["n"], r["seed"], r["planner"]))
    with open(os.path.join(cfg["out_dir"], cfg.get("out_name", "rz.jsonl")), "w") as out:
        out.writelines(json.dumps(r) + "\n" for r in rows)
    print(f"invalid plans: {sum(r.get('invalid', False) for r in rows)}")


if __name__ == "__main__":
    main(sys.argv[1])
