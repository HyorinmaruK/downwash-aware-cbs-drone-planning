"""Validation of eecbs_full against optimal CBS on small instances: for every
(cell, seed, N) where CBS proves the optimum C* within the time limit, check that
EECBS (w in 1.0, 1.05, 1.2) returns a verified plan with cost <= w * LB, LB <= C*,
and cost <= w * C*. One JSON line per run goes to <out_dir>/runs.jsonl.
Usage: python -m ext.validate_eecbs experiment.json"""
import itertools
import json
import os
import sys

import numpy as np

from cfmp import world
from cfmp.bench import run_one
from cfmp.search import Grid

CFG = {"time_limit_s": 30, "horizon": 600, "ecbs_w": 1.2, "budget": 1000}
WS = (1.0, 1.05, 1.2)


def main(path=None):
    out_dir = (json.load(open(path)).get("validation_out_dir") if path else None) or "results/eecbs-validation"
    os.makedirs(out_dir, exist_ok=True)
    checked = viol = unsolved = 0
    ratios = {w: [] for w in WS}
    cases = list(itertools.product(["random", "urban", "warehouse"], [0.1, 0.2, 0.3], range(10)))
    with open(os.path.join(out_dir, "runs.jsonl"), "w") as out:
        for done, (fam, dens, seed) in enumerate(cases):
            print(f"validation instances done {done}/{len(cases)}", flush=True)
            free = world.make_map(fam, dens, np.random.default_rng(seed))
            inst = world.sample_instance(free, 16, np.random.default_rng(10_000 + seed), 10)
            grid = Grid(inst.free)
            for n in (8, 16):
                ref = run_one("cbs", inst, grid, n, seed, CFG)
                out.write(json.dumps({"family": fam, "density": dens, "role": "reference", **ref}) + "\n")
                if not ref["success"]:
                    unsolved += 1
                    continue
                opt = ref["soc"]
                for w in WS:
                    r = run_one("eecbs-full", inst, grid, n, seed, {**CFG, "eecbs_w": w})
                    checked += 1
                    ok = (r["success"] and r["soc"] <= w * r["lb"] + 1e-9 and r["lb"] <= opt
                          and r["soc"] <= w * opt + 1e-9)
                    out.write(json.dumps({"family": fam, "density": dens, "role": "check", "w": w,
                                          "optimum": opt, "bounds_ok": ok, **r}) + "\n")
                    out.flush()
                    if r["success"]:
                        ratios[w].append(r["soc"] / opt)
                    if not ok:
                        viol += 1
                        print("VIOLATION", fam, dens, seed, n, w, json.dumps(r)[:200], flush=True)
    print(f"validation instances done {len(cases)}/{len(cases)}", flush=True)
    print(f"instances without a CBS optimum in 30 s: {unsolved}")
    print(f"EECBS runs checked: {checked}, violations (unsolved counted): {viol}")
    for w in WS:
        x = ratios[w]
        print(f"w={w}: solved {len(x)}, cost/C* max {max(x):.4f}, mean {sum(x)/len(x):.4f}, optimal {sum(v == 1 for v in x)}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
