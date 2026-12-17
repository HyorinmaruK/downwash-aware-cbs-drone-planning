"""Benchmark driver (paper Sec. VI): python -m cfmp.bench experiment.json

For every (map family, obstacle density) cell of the config it runs each
planner on nested instances (the first N start-goal pairs of each seed's map),
checks every plan with the independent verifier and writes one JSON line per
run to results/runs.jsonl. Cells run in parallel worker processes, one thread
each; the runs inside a cell are sequential, so all planners are timed alike.
"""
import json
import multiprocessing
import os
import random
import statistics
import sys
import time

import numpy as np

from . import geometry, trajectory, world
from .geometry import DT, H
from .planners import Problem, Result, cbs, cp_cbs, ecbs, eecbs, eecbs_full, pp
from .search import Grid, Timeout
from .verify import verify

DEFAULTS = {"families": ["random"], "densities": [0.2], "n": [8, 16, 32, 64, 128], "seeds": 10,
            "planners": ["pp-fixed", "pp-rr", "cbs", "ecbs", "cpcbs4", "cpcbs8", "cpcbs16"],
            "time_limit_s": 60, "budget": 1000, "ecbs_w": 1.2, "horizon": 600, "min_dist": 10,
            "prune_below": 0.1, "jobs": 1, "instrument": False}


def solve(name, prob, seed, cfg):
    """Planner `name`: pp-fixed, pp-rr, cbs, ecbs, eecbs, eecbs-full, cpcbs<k>, or cpcbs-n (k = N, no budget)."""
    if name == "pp-fixed":
        return pp(prob, prob.fixed_order())
    if name == "pp-rr":
        return pp(prob, prob.fixed_order(), random.Random(seed))
    if name == "cbs":
        paths, expanded = cbs(prob, range(prob.n))
        plan = [paths[i] for i in range(prob.n)] if paths else None
        return Result(plan, expanded, lower_bound=sum(len(p) - 1 for p in plan) if plan else None)
    if name == "ecbs":
        paths, expanded, lb = ecbs(prob, cfg["ecbs_w"])
        return Result([paths[i] for i in range(prob.n)] if paths else None, expanded, lower_bound=lb)
    if name == "eecbs":
        paths, expanded, lb = eecbs(prob, cfg.get("eecbs_w", cfg["ecbs_w"]))
        return Result([paths[i] for i in range(prob.n)] if paths else None, expanded, lower_bound=lb)
    if name == "eecbs-full":
        paths, expanded, lb = eecbs_full(prob, cfg.get("eecbs_w", cfg["ecbs_w"]))
        return Result([paths[i] for i in range(prob.n)] if paths else None, expanded, lower_bound=lb)
    if name.startswith("cpcbs"):
        k = name[len("cpcbs"):]
        unlimited = k == "-n"
        return cp_cbs(prob, prob.n if unlimited else int(k), None if unlimited else cfg["budget"],
                      random.Random(seed))
    raise ValueError(f"unknown planner {name!r}")


def run_one(name, inst, grid, n, seed, cfg):
    """One timed run; the time includes the heuristics and the shared shortest paths."""
    row = {"planner": name, "n": n, "seed": seed}
    trace = {"phase": "setup"}                         # instrumentation only (Task E)
    t0 = time.monotonic()
    try:
        prob = Problem(grid, inst.starts[:n], inst.goals[:n], t0 + cfg["time_limit_s"], cfg["horizon"])
        prob.trace = trace
        prob.instrument = bool(cfg.get("instrument"))
        res = solve(name, prob, seed, cfg)
    except Timeout:
        out = {**row, "success": False, "reason": "timeout", "time_s": cfg["time_limit_s"]}
        if cfg.get("instrument") and name.startswith("cpcbs"):
            out.update(timeout_phase=trace["phase"], **{k: trace[k] for k in ("merges", "failed_merges", "restarts")
                                                         if k in trace})
            if "cluster_sizes" in trace:
                out.update(cluster_sizes=trace["cluster_sizes"], max_cluster=max(trace["cluster_sizes"]),
                           t_phase1=round(trace["t_phase1"], 3), left_cap=trace["left_cap"],
                           left_failed=trace["left_failed"])
            elif "t_start" in trace:
                out["t_setup"] = round(trace["t_start"] - t0, 3)
        return out
    row["time_s"] = round(time.monotonic() - t0, 3)
    if res.paths is None:
        return {**row, "success": False, "reason": "no plan"}
    errors = verify(inst.free, inst.starts[:n], inst.goals[:n],
                    [[grid.xyz(v) for v in p] for p in res.paths])
    soc, lb0 = sum(len(p) - 1 for p in res.paths), sum(prob.d0)
    lb = max(res.lower_bound or 0, lb0)               # best lower bound on the optimum this run certifies
    moves = sum(a != b for p in res.paths for a, b in zip(p, p[1:]))
    if cfg.get("trajectory") and not errors:           # smooth the plan and re-verify it (untimed, Sec. V)
        t1 = time.monotonic()
        T = max(map(len, res.paths))
        P = grid.coords[np.array([p + [p[-1]] * (T - len(p)) for p in res.paths])]
        _, st = trajectory.refine(P, geometry.R, geometry.RZ)
        row.update(traj_ok=st["ok"], traj_min_sep=st["min_sep"], traj_pass=st["pass_through"],
                   traj_straight=st["straight"], traj_stops=st["stops_added"], traj_vmax=st["vmax"],
                   traj_amax=st["amax"], traj_stretch=st["stretch"], traj_time_s=round(time.monotonic() - t1, 3))
    if res.induced is not None:                        # prioritized planning instrumentation (H4)
        row.update(reroutes=res.reroutes, induced=res.induced)
    return {**row, "success": not errors, "reason": errors[0] if errors else "ok",
            "invalid": bool(errors), "soc": soc, "lb0": lb0, "soc_ratio": round(soc / lb0, 4),
            "lb": lb, "gap_cert": round(soc / lb, 4),
            "makespan_s": max(len(p) - 1 for p in res.paths) * DT, "length_m": moves * H,
            "resolved": res.resolved, "restarts": res.restarts, "merges": res.merges,
            "failed_merges": res.failed_merges,
            **({"cluster_sizes": res.cluster_sizes, "max_cluster": max(res.cluster_sizes),
                "t_setup": round(trace.get("t_start", t0) - t0, 3),
                "t_phase1": round(res.t_phase1, 3), "t_phase2": round(res.t_phase2, 3),
                "left_cap": res.left_cap, "left_failed": res.left_failed, "resolved_phase1": res.resolved_phase1}
               if cfg.get("instrument") and res.cluster_sizes is not None else {})}


def n0_conflicts(grid, inst, n):
    """Conflicts among the drones' independent shortest paths (instance difficulty)."""
    prob = Problem(grid, inst.starts[:n], inst.goals[:n])
    return int(prob.conflicts(prob.init)[0].sum()) // 2


def cell(rows):
    """Summary of a set of runs."""
    solved = [r for r in rows if r["success"]]
    med = lambda key, rs: round(statistics.median(r[key] for r in rs), 4) if rs else None
    return {"success": round(len(solved) / len(rows), 3), "soc_ratio": med("soc_ratio", solved),
            "gap_cert": med("gap_cert", solved), "time_s": med("time_s", rows),
            "resolved": med("resolved", solved)}


def run_cell(job):
    """All runs of one (family, density) cell, with the pruning rule of Sec. VI."""
    family, density, cfg = job
    tag = f"{family}-{round(density * 100)}"
    instances = []
    for seed in range(cfg["seeds"]):
        free = world.make_map(family, density, np.random.default_rng(seed))
        inst = world.sample_instance(free, max(cfg["n"]), np.random.default_rng(10_000 + seed), cfg["min_dist"])
        instances.append((inst, Grid(inst.free)))
    ns, alive, rows = sorted(cfg["n"]), list(cfg["planners"]), []
    out_dir = cfg.get("out_dir", "results")
    with open(f"{out_dir}/runs-{tag}.jsonl", "w") as out:
        for n in ns:
            for seed, (inst, grid) in enumerate(instances):
                n0 = n0_conflicts(grid, inst, n)
                for name in alive:
                    row = {"family": family, "density": density, "n0": n0,
                           **run_one(name, inst, grid, n, seed, cfg)}
                    out.write(json.dumps(row) + "\n")
                    out.flush()
                    rows.append(row)
                    print(f"[{tag}] {name:>8} N={n:<3} seed={seed} {row['reason'][:40]:<8} t={row['time_s']:.2f}s"
                          + (f" soc/lb0={row['soc_ratio']:.3f} gap<={row['gap_cert']:.3f}" if row["success"] else ""),
                          flush=True)
            for name in list(alive):
                success = cell([r for r in rows if r["planner"] == name and r["n"] == n])["success"]
                if success < cfg["prune_below"]:
                    alive.remove(name)
                    print(f"[{tag}] pruned {name}: solved {success:.0%} at N={n}", flush=True)
    return rows


def main(path):
    cfg = {**DEFAULTS, **json.load(open(path))}
    if "family" in cfg:                               # single-cell configs of the pilot
        cfg["families"], cfg["densities"] = [cfg.pop("family")], [cfg.pop("density")]
    print("config " + json.dumps(cfg, sort_keys=True), flush=True)
    out_dir = cfg.get("out_dir", "results")       # optional keys, absent from experiment.json
    os.makedirs(out_dir, exist_ok=True)
    jobs = [(f, d, cfg) for f in cfg["families"] for d in cfg["densities"]]
    rows = []
    with multiprocessing.get_context("spawn").Pool(min(cfg["jobs"], len(jobs))) as pool:
        for k, cell_rows in enumerate(pool.imap_unordered(run_cell, jobs), 1):
            rows += cell_rows
            print(f"cells done {k}/{len(jobs)}", flush=True)
    order = {name: i for i, name in enumerate(cfg["planners"])}
    rows.sort(key=lambda r: (r["family"], r["density"], r["n"], r["seed"], order[r["planner"]]))
    with open(os.path.join(out_dir, cfg.get("out_name", "runs.jsonl")), "w") as out:
        out.writelines(json.dumps(r) + "\n" for r in rows)
    ns, planned = sorted(cfg["n"]), len(jobs) * cfg["seeds"]
    print("\nplanner      N  solved  med time (s)  med SOC/LB0  med gap bound  (pooled over cells)")
    for name in cfg["planners"]:
        for n in ns:
            rs = [r for r in rows if r["planner"] == name and r["n"] == n]
            c = cell(rs) if rs else None
            solved = sum(r["success"] for r in rs) / planned
            print(f"{name:<9} {n:>4}  {solved:>6.0%}  {c['time_s'] if c else '-':>12}  "
                  f"{c['soc_ratio'] if c and c['soc_ratio'] is not None else '-':>11}  "
                  f"{c['gap_cert'] if c and c['gap_cert'] is not None else '-':>13}")
    print(f"\ninvalid plans: {sum(r.get('invalid', False) for r in rows)}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "experiment.json")
