"""External validation on MovingAI MAPF benchmark instances against the official EECBS.

    python -m ext.movingai experiment.json

The instances are the first k agents of the "random" scenarios of two maps from the MAPF
benchmark of Stern et al. (data/movingai/): 4-connected 2D grids with the standard MAPF
conflicts (vertex and swapping) and agents that stay at their goals. Our planners run
unchanged on them: the map is one voxel layer, and the drone ellipsoid is replaced by a
point model with radii r = r_z = 0.125 m on the 0.5 m cells. Since 2r < h / sqrt(2), the
exact step test of Eq. (2) then reports exactly the vertex and swapping conflicts
(tests/test_ext.py checks every pair of moves). The official EECBS (Li, Ruml and Koenig
2021, built by ext/build_eecbs.sh) runs with suboptimality 1.0, which makes it optimal,
and 1.2; its plans are re-checked with our verifier. One JSON line per run goes to
<out_dir>/runs.jsonl, and the cross-checks against the official optimum are printed.
"""
import csv
import json
import multiprocessing
import os
import subprocess
import sys
import tempfile
import time

import numpy as np

from cfmp import bench
from cfmp.search import Grid
from cfmp.world import Instance
from ext import rz_bench

POINT_R = 0.125
DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "movingai")
EECBS = os.path.join(".cache", "eecbs", "eecbs")


def load_map(path):
    """Free cells of a MovingAI .map file as a (width, height, 1) array indexed [x, y, 0]."""
    lines = open(path).read().split("\n")
    height, width = int(lines[1].split()[1]), int(lines[2].split()[1])
    rows = lines[4:4 + height]
    return np.array([[c in ".GS" for c in row[:width]] for row in rows]).T[:, :, None].copy()


def load_scen(path, k):
    """Starts and goals of the first k agents of a .scen file as (x, y, 0) voxels."""
    rows = [line.split("\t") for line in open(path).read().split("\n")[1:] if line.strip()]
    return [(int(r[4]), int(r[5]), 0) for r in rows[:k]], [(int(r[6]), int(r[7]), 0) for r in rows[:k]]


def official(map_path, scen_path, k, w, limit):
    """One run of the official EECBS: its statistics and its plan as (x, y, 0) paths (None on failure)."""
    with tempfile.TemporaryDirectory() as tmp:
        stats, out_paths = os.path.join(tmp, "stats.csv"), os.path.join(tmp, "paths.txt")
        t0 = time.monotonic()
        subprocess.run([EECBS, "-m", map_path, "-a", scen_path, "-k", str(k), "-t", str(limit), "-s", "0",
                        f"--suboptimality={w}", "-o", stats, f"--outputPaths={out_paths}"],
                       capture_output=True, text=True, timeout=limit + 120, check=True)
        wall = time.monotonic() - t0
        st = next(csv.DictReader(open(stats)))
        cost = int(float(st["solution cost"]))
        paths = None
        if cost >= 0:
            paths = [[(int(c), int(r), 0) for r, c in (s.strip().strip("()").split(",")
                                                       for s in line.split(": ", 1)[1].split("->") if s.strip())]
                     for line in open(out_paths) if line.startswith("Agent")]
    return {"eecbs_runtime_s": round(float(st["runtime"]), 3), "time_s": round(wall, 3), "soc": cost,
            "lb": float(st["min f value"]), "expanded": int(float(st["#high-level expanded"]))}, paths


def run_map(job):
    """Every run on one map: k ascending, all scenarios, our planners and the official EECBS,
    with the pruning rule of the benchmark applied per planner."""
    spec, cfg = job
    rz_bench.install(POINT_R, POINT_R)
    name = spec["name"]
    map_path = os.path.join(DATA, f"{name}.map")
    free = load_map(map_path)
    grid = Grid(free)
    alive = list(cfg["planners"]) + [f"eecbs-official-w{w}" for w in cfg["eecbs_w"]]
    rows, total, done_inst = [], len(spec["ks"]) * len(spec["scens"]), 0
    with open(os.path.join(cfg["out_dir"], f"runs-{name}.jsonl"), "w") as out:
        for k in sorted(spec["ks"]):
            for scen in spec["scens"]:
                print(f"[{name}] instances done {done_inst}/{total}", flush=True)
                done_inst += 1
                scen_path = os.path.join(DATA, f"{name}-random-{scen}.scen")
                starts, goals = load_scen(scen_path, k)
                inst = Instance(free, starts, goals)
                n0 = bench.n0_conflicts(grid, inst, k)
                for planner in alive:
                    if planner.startswith("eecbs-official"):
                        w = float(planner.rsplit("w", 1)[1])
                        st, paths = official(map_path, scen_path, k, w, cfg["time_limit_s"])
                        row = {"planner": planner, "n": k, "seed": scen, **st, "success": paths is not None}
                        if paths is not None:
                            errors = bench.verify(free, starts, goals, paths)
                            row.update(invalid=bool(errors), reason=errors[0] if errors else "ok",
                                       success=not errors, soc_from_paths=sum(len(p) - 1 for p in paths))
                        else:
                            row["reason"] = "timeout or no plan"
                    else:
                        row = bench.run_one(planner, inst, grid, k, scen, cfg)
                    row = {"map": name, "scen": scen, "k": k, "n0": n0, **row}
                    out.write(json.dumps(row) + "\n")
                    out.flush()
                    rows.append(row)
                    print(f"[{name}] {planner:>22} k={k:<4} scen={scen:<3} {row.get('reason', '')[:24]:<12} "
                          f"t={row['time_s']:.2f}s" + (f" soc={row['soc']}" if row["success"] else ""), flush=True)
            for planner in list(alive):
                done = [r for r in rows if r["planner"] == planner and r["k"] == k]
                if sum(r["success"] for r in done) < cfg["prune_below"] * len(done):
                    alive.remove(planner)
                    print(f"[{name}] pruned {planner} after k={k}", flush=True)
    print(f"[{name}] instances done {total}/{total}", flush=True)
    return rows


def checks(rows):
    """Cross-checks against the official optimum (EECBS with suboptimality 1.0)."""
    opt = {(r["map"], r["scen"], r["k"]): r["soc"] for r in rows
           if r["planner"] == "eecbs-official-w1.0" and r["success"]}
    lines = [f"instances with an official optimum: {len(opt)}"]
    for planner in sorted({r["planner"] for r in rows}):
        rs = [r for r in rows if r["planner"] == planner and r["success"] and (r["map"], r["scen"], r["k"]) in opt]
        if not rs:
            continue
        o = [opt[(r["map"], r["scen"], r["k"])] for r in rs]
        lines.append(f"{planner:>22}: on {len(rs)} instances, cost = optimum on {sum(r['soc'] == x for r, x in zip(rs, o))}, "
                     f"cost < optimum on {sum(r['soc'] < x for r, x in zip(rs, o))}, "
                     f"lower bound > optimum on {sum(r.get('lb', 0) > x + 1e-9 for r, x in zip(rs, o))}, "
                     f"max cost / optimum {max(r['soc'] / x for r, x in zip(rs, o)):.4f}")
    bad = [r for r in rows if r.get("invalid") or (r.get("soc_from_paths") not in (None, r.get("soc")))]
    lines.append(f"plans rejected by the verifier or with a cost that disagrees with the paths: {len(bad)}")
    return lines


def main(path):
    cfg = {**bench.DEFAULTS, **json.load(open(path))}
    cfg["out_dir"] = cfg.get("movingai_out_dir", "results/movingai")
    print("config " + json.dumps(cfg, sort_keys=True), flush=True)
    subprocess.run(["bash", "ext/build_eecbs.sh", os.path.dirname(EECBS)], check=True)
    os.makedirs(cfg["out_dir"], exist_ok=True)
    jobs = [(spec, cfg) for spec in cfg["movingai"]]
    rows = []
    with multiprocessing.get_context("spawn").Pool(min(cfg["jobs"], len(jobs))) as pool:
        for k, map_rows in enumerate(pool.imap_unordered(run_map, jobs), 1):
            rows += map_rows
            print(f"maps done {k}/{len(jobs)}", flush=True)
    rows.sort(key=lambda r: (r["map"], r["k"], r["scen"], r["planner"]))
    with open(os.path.join(cfg["out_dir"], "runs.jsonl"), "w") as out:
        out.writelines(json.dumps(r) + "\n" for r in rows)
    print("\n".join(checks(rows)))


if __name__ == "__main__":
    main(sys.argv[1])
