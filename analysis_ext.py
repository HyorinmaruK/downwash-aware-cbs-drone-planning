"""Analysis of the extension studies, recomputed from the raw records in data/.

    python analysis_ext.py eecbs       [--latex figs/tab-eecbs.tex]     # data/eecbs-full.jsonl
    python analysis_ext.py validation                                   # data/eecbs-validation.jsonl
    python analysis_ext.py rz          [--latex figs/tab-rz.tex]        # data/rz.jsonl
    python analysis_ext.py movingai    [--latex figs/tab-movingai.tex]  # data/movingai-runs.jsonl
    python analysis_ext.py trajectory  [--latex figs/tab-traj.tex]      # trajectory layer, all three studies
    python analysis_ext.py h4                                           # data/runs.jsonl and data/rz.jsonl
    python analysis_ext.py dynamics                                     # data/dynamics.txt
    python analysis_ext.py all                                          # everything above

The records are written by the runners (cfmp.bench, ext.rz_bench, ext.validate_eecbs, ext.movingai,
ext.dynamics_study), one JSON object per run; --records points a study at another file, e.g. the
results/ folder of a fresh run. Every number is computed here; nothing is typed in.
"""
import argparse
import json
import math
import random
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

import main_results as mr

DATA = Path(__file__).resolve().parent / "data"
if "eecbs-full" not in mr.PLANNERS:                       # register the EECBS of the study (main study untouched)
    mr.PLANNERS = list(mr.PLANNERS) + ["eecbs-full"]
mr.LABEL["eecbs-full"] = "EECBS"
mr.TEX["eecbs-full"] = "EECBS"


def records(path, limit=False):
    """The records of one study; with limit, a plan returned after the 60 s limit counts as a failure."""
    if not Path(path).exists():
        sys.exit(f"{path} does not exist; run the study first (see README.md)")
    rows = [json.loads(line) for line in open(path)]
    return [mr.within_limit(r) for r in rows] if limit else rows


def boot_median(xs, rng, reps=2000):
    if not xs:
        return float("nan"), float("nan"), float("nan")
    b = sorted(mr.median([rng.choice(xs) for _ in xs]) for _ in range(reps))
    return mr.median(xs), b[int(0.025 * reps)], b[int(0.975 * reps) - 1]


def summary(s, n, rng):
    """Per planner at team size n: solved/total, Wilson CI, median runtime, median excess [CI], median certified gap."""
    inst = s.select(n=n)
    out = {}
    for p in s.planners:
        k = sum(s.get(p, i)["success"] for i in inst)
        lo, hi = mr.wilson(k, len(inst))
        gaps = [mr.gap(r) for r in s.solved(p, inst) if "lb" in r]
        out[p] = dict(k=k, total=len(inst), succ=100 * k / len(inst), lo=100 * lo, hi=100 * hi,
                      time=mr.median([s.time(p, i) for i in inst]), excess=boot_median(s.excess(p, inst), rng),
                      gap=mr.median(gaps), opt=(100 * sum(g < 1e-9 for g in gaps) / len(gaps)) if gaps else float("nan"))
    return out


def print_summary(title, s, n, out):
    print(f"{title} N={n} ({len(s.select(n=n))} instances): solved % [Wilson 95 %], median time s, "
          f"median excess % [bootstrap 95 %], median certified gap %, certified optimal %")
    for p, o in out.items():
        e = o["excess"]
        print(f"  {mr.LABEL[p]:<12} {o['k']:>3}/{o['total']:<3} {o['succ']:5.1f} [{o['lo']:5.1f}, {o['hi']:5.1f}]"
              f"  t={o['time']:6.2f}  excess {e[0]:5.2f} [{e[1]:5.2f}, {e[2]:5.2f}]  gap {mr.fmt(o['gap'], 2):>5}"
              f"  opt {mr.fmt(o['opt'], 0):>3}%")


def eecbs(args):
    """ECBS, EECBS and CP-CBS (k=8) on the nine cells of the main study (same seeds and protocol)."""
    rows = records(args.records or DATA / "eecbs-full.jsonl", limit=True)
    s = mr.Study([r for r in rows if not r.get("invalid")])
    print(f"EECBS study: {len(s.run)} runs, {len(s.cells)} cells, planners {s.planners}, N {s.ns}; "
          f"plans rejected by the verifier: {sum(bool(r.get('invalid')) for r in rows)}")
    print("\n".join(mr.by_size(s)))
    rng = random.Random(0)
    for n in [n for n in s.ns if n >= 64]:
        print_summary("EECBS study", s, n, summary(s, n, rng))
    mr.BASELINES = ["ecbs", "eecbs-full"]
    print("\n".join(mr.paired_bootstrap(s, "cpcbs8")))
    mr.BASELINES = ["ecbs"]
    print("\n".join(mr.paired_bootstrap(s, "eecbs-full")))
    for n in [n for n in s.ns if n >= 64]:
        inst = s.select(n=n)
        for b in ("ecbs", "eecbs-full"):
            both = [i for i in inst if s.get(b, i)["success"] and s.get("cpcbs8", i)["success"]]
            tr = [s.get("cpcbs8", i)["time_s"] / s.get(b, i)["time_s"] for i in both]
            print(f"N={n}: median paired runtime ratio CP-CBS k=8 / {mr.LABEL[b]} on {len(both)} instances both solve: "
                  f"{mr.median(tr):.3f}")
        both = [i for i in inst if s.get("ecbs", i)["success"] and s.get("eecbs-full", i)["success"]]
        tr = [s.get("eecbs-full", i)["time_s"] / s.get("ecbs", i)["time_s"] for i in both]
        print(f"N={n}: median paired runtime ratio EECBS / ECBS on {len(both)} instances both solve: {mr.median(tr):.3f}")
        only = lambda a, b: sum(s.get(a, i)["success"] and not s.get(b, i)["success"] for i in inst)
        print(f"N={n}: solved by EECBS not ECBS {only('eecbs-full', 'ecbs')}, by ECBS not EECBS {only('ecbs', 'eecbs-full')}; "
              f"by CP-CBS not EECBS {only('cpcbs8', 'eecbs-full')}, by EECBS not CP-CBS {only('eecbs-full', 'cpcbs8')}")
    print("\n".join(mr.cell_bootstrap(s, max(s.ns), "cpcbs8", "eecbs-full")))
    if args.latex:
        n, o = max(s.ns), summary(s, max(s.ns), random.Random(0))
        with open(args.latex, "w") as f:
            f.write("\\begin{tabular}{@{}lrrrr@{}}\n\\toprule\n"
                    "Planner & Solved (\\%) & Time (s) & Cost (\\%) & Cert.\\ gap (\\%) \\\\\n\\midrule\n")
            for p in ["ecbs", "eecbs-full", "cpcbs8"]:
                r = o[p]
                f.write(f"{mr.TEX[p]} & {r['succ']:.0f} [{r['lo']:.0f}, {r['hi']:.0f}] & {r['time']:.2f} & "
                        f"{r['excess'][0]:.2f} & {mr.fmt(r['gap'], 2)} \\\\\n")
            f.write("\\bottomrule\n\\end{tabular}\n")
        print(f"wrote {args.latex}")


def validation(args):
    """EECBS against the CBS optimum on small instances: bounds and cost ratios."""
    rows = records(args.records or DATA / "eecbs-validation.jsonl")
    ref = [r for r in rows if r["role"] == "reference"]
    chk = [r for r in rows if r["role"] == "check"]
    print(f"EECBS validation: {len(ref)} CBS reference runs ({sum(r['success'] for r in ref)} with a proven optimum), "
          f"{len(chk)} EECBS runs; all bounds hold on {sum(r['bounds_ok'] for r in chk)}/{len(chk)}; "
          f"plans rejected by the verifier: {sum(bool(r.get('invalid')) for r in rows)}")
    for w in sorted({r["w"] for r in chk}):
        x = [r["soc"] / r["optimum"] for r in chk if r["w"] == w and r["success"]]
        print(f"  w={w}: solved {len(x)}/{sum(r['w'] == w for r in chk)}, cost/C* max {max(x):.4f}, "
              f"mean {statistics.fmean(x):.4f}, optimal {sum(abs(v - 1) < 1e-12 for v in x)}")


def rz(args):
    """Downwash sensitivity, one study per vertical radius."""
    rows = records(args.records or DATA / "rz.jsonl", limit=True)
    print(f"r_z study: {len(rows)} runs; plans rejected by the verifier: {sum(bool(r.get('invalid')) for r in rows)}")
    rng, res = random.Random(0), {}
    for v in sorted({r["rz"] for r in rows}):
        s = mr.Study([r for r in rows if r["rz"] == v and not r.get("invalid")])
        print(f"\n=== r_z = {v} m: {len(s.run)} runs, {len(s.cells)} cells, N {s.ns}")
        print("\n".join(mr.by_size(s)))
        n0 = {n: mr.median([s.n0[i] for i in s.select(n=n)]) for n in s.ns}
        print("  median initial conflicts N0 by N: " + ", ".join(f"N={n}: {x:g}" for n, x in n0.items()))
        n = max(s.ns)
        out = summary(s, n, rng)
        print_summary(f"r_z={v}", s, n, out)
        mr.BASELINES = [b for b in ("pp-rr", "cbs", "ecbs") if b in s.planners]
        print("\n".join(l for l in mr.paired_bootstrap(s, "cpcbs8") if f"N={n} " in l or "Paired" in l))
        res[v] = (out, n0[n])
    if args.latex and res:
        with open(args.latex, "w") as f:
            f.write("\\begin{tabular}{@{}l" + "r" * len(res) + "@{}}\n\\toprule\n & "
                    + " & ".join(f"$r_z={v}$\\,m" for v in res) + " \\\\\n\\midrule\n")
            f.write("Median $N_0$ & " + " & ".join(f"{res[v][1]:g}" for v in res) + " \\\\\n")
            for p in ["pp-rr", "cbs", "ecbs", "cpcbs8"]:
                f.write(f"{mr.TEX[p]} solved (\\%) & " + " & ".join(f"{res[v][0][p]['succ']:.0f}" for v in res) + " \\\\\n")
            for p in ["pp-rr", "ecbs", "cpcbs8"]:
                f.write(f"{mr.TEX[p]} cost (\\%) & " + " & ".join(f"{res[v][0][p]['excess'][0]:.2f}" for v in res) + " \\\\\n")
            f.write("CP-CBS cert.\\ gap (\\%) & " + " & ".join(mr.fmt(res[v][0]["cpcbs8"]["gap"], 2) for v in res)
                    + " \\\\\n\\bottomrule\n\\end{tabular}\n")
        print(f"wrote {args.latex}")


OURS = ["pp-rr", "cbs", "ecbs", "cpcbs8", "cpcbs16"]
OFFICIAL = {"eecbs-official-w1.0": "EECBS* ($w{=}1$)", "eecbs-official-w1.2": "EECBS* ($w{=}1.2$)"}


def movingai(args):
    """Point-model runs on the MovingAI maps against the official EECBS binary (w = 1 gives the optimum)."""
    rows = records(args.records or DATA / "movingai-runs.jsonl")
    planners = [p for p in OURS + list(OFFICIAL) if any(r["planner"] == p for r in rows)]
    opt = {(r["map"], r["k"], r["scen"]): r["soc"] for r in rows if r["planner"] == "eecbs-official-w1.0" and r["success"]}
    bad = [r for r in rows if r.get("invalid") or r.get("soc_from_paths") not in (None, r.get("soc"))]
    print(f"MovingAI study: {len(rows)} runs on {len({(r['map'], r['k'], r['scen']) for r in rows})} instances; "
          f"official optimum on {len(opt)}; plans rejected by the verifier or with a cost that disagrees with "
          f"the paths: {len(bad)}")
    run = {(r["planner"], r["map"], r["k"], r["scen"]): r for r in rows}
    table = []
    for m in sorted({r["map"] for r in rows}):
        ks = sorted({r["k"] for r in rows if r["map"] == m})
        scens = sorted({r["scen"] for r in rows if r["map"] == m})
        print(f"{m}: solved out of {len(scens)} scenarios per k (pruned runs count as failures)")
        print("  planner                " + " ".join(f"k={k:<4}" for k in ks))
        for p in planners:
            ok = [sum(run.get((p, m, k, sc), {}).get("success", False) for sc in scens) for k in ks]
            print(f"  {p:<22} " + " ".join(f"{x:<6}" for x in ok))
            table.append((m, p, ks, ok, len(scens)))
    print("Against the official optimum C* (instances where both solved):")
    for p in planners:
        rs = [(r, opt[(r["map"], r["k"], r["scen"])]) for r in rows
              if r["planner"] == p and r["success"] and (r["map"], r["k"], r["scen"]) in opt]
        if not rs:
            continue
        ratio = [r["soc"] / c for r, c in rs]
        lb_ok = sum(r.get("lb", 0) <= c + 1e-9 for r, c in rs)
        print(f"  {p:<22} {len(rs):3d} instances: cost = C* on {sum(abs(x - 1) < 1e-12 for x in ratio):3d}, "
              f"cost < C* on {sum(x < 1 - 1e-12 for x in ratio)}, lower bound <= C* on {lb_ok}/{len(rs)}, "
              f"median cost/C* {mr.median(ratio):.4f}, max {max(ratio):.4f}")
    ours = [r for r in rows if r["planner"] in OURS and r["success"]]
    print(f"Our verified plans with trajectory refinement: {sum('traj_ok' in r for r in ours)}/{len(ours)}, "
          f"certified: {sum(r.get('traj_ok', False) for r in ours)}")
    if args.latex:
        maps = sorted({r["map"] for r in rows})
        width = max(len({r["k"] for r in rows if r["map"] == m}) for m in maps)
        with open(args.latex, "w") as f:
            f.write("\\begin{tabular}{@{}l" + "r" * width + "@{}}\n\\toprule\n")
            for j, m in enumerate(maps):
                ks = sorted({r["k"] for r in rows if r["map"] == m})
                pad = " &" * (width - len(ks))
                f.write(("\\midrule\n" if j else "") + f"\\texttt{{{m}}}, $k$ & " + " & ".join(map(str, ks)) + pad
                        + " \\\\\n\\midrule\n")
                for mm, p, _, ok, _ in table:
                    if mm == m:
                        f.write(f"{OFFICIAL.get(p, mr.TEX.get(p, p))} & " + " & ".join(map(str, ok)) + pad + " \\\\\n")
            f.write("\\bottomrule\n\\end{tabular}\n")
        print(f"wrote {args.latex}")


def trajectory(args):
    """Trajectory layer on every verified plan of the studies that ran it."""
    studies = [("EECBS study", DATA / "eecbs-full.jsonl"), ("r_z study", DATA / "rz.jsonl"),
               ("MovingAI study", DATA / "movingai-runs.jsonl")]
    lines = []
    for name, path in studies:
        if not path.exists():
            print(f"{name}: {path.name} not found, skipped")
            continue
        rows = [r for r in records(path) if r["success"] and "traj_ok" in r]
        groups = defaultdict(list)
        for r in rows:
            groups[r.get("rz", "-")].append(r)
        for g, rs in sorted(groups.items(), key=lambda kv: str(kv[0])):
            ok = sum(r["traj_ok"] for r in rs)
            near = [r["traj_min_sep"] for r in rs if r["traj_min_sep"] is not None]   # None: no pair ever nearby
            stops = [r["traj_stops"] for r in rs]
            passed = [r["traj_pass"] for r in rs if r["traj_straight"] > 0]
            label = name + (f", r_z={g}" if g != "-" else "")
            print(f"{label}: {len(rs)} verified plans refined, certified {ok}/{len(rs)}; min separation "
                  f"{min(near):.3f} (>= 2 required; {len(rs) - len(near)} plans have no nearby pair); plans with stops added "
                  f"{sum(x > 0 for x in stops)} (max {max(stops)}); straight waypoints flown through: median "
                  f"{100 * mr.median(passed):.2f} %, min {100 * min(passed):.2f} %; reference stretch for "
                  f"3 m/s, 6 m/s^2: {Counter(r['traj_stretch'] for r in rs).most_common(3)}; "
                  f"refinement time median {mr.median([r['traj_time_s'] for r in rs]):.3f} s, "
                  f"max {max(r['traj_time_s'] for r in rs):.2f} s")
            lines.append((label, len(rs), ok, min(near), sum(x > 0 for x in stops),
                          100 * mr.median(passed), max(r['traj_time_s'] for r in rs)))
    if args.latex and lines:
        with open(args.latex, "w") as f:
            f.write("\\begin{tabular}{@{}lrrrrr@{}}\n\\toprule\nStudy & Plans & Certified & Min.\\ sep. & "
                    "Stops added & Max.\\ time (s) \\\\\n\\midrule\n")
            for label, n, ok, ms, st, _, tmax in lines:
                f.write(f"{label.replace('r_z', '$r_z$')} & {n} & {ok} & {ms:.3f} & {st} & {tmax:.2f} \\\\\n")
            f.write("\\bottomrule\n\\end{tabular}\n")
        print(f"wrote {args.latex}")


def _fit(ps):
    xs, ys = [math.log(x) for x, _ in ps], [math.log(y) for _, y in ps]
    mx, my = statistics.fmean(xs), statistics.fmean(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx


def _slope(rows, reps=2000, seed=0):
    """Slope of log(resolved) on log(N0) with a bootstrap over (cell, seed) maps (instances are nested in N)."""
    units = defaultdict(list)
    for r in rows:
        units[(r["family"], r["density"], r["seed"])].append((r["n0"], r["resolved"]))
    keys, rng = sorted(units), random.Random(seed)
    b = sorted(_fit([q for _ in keys for q in units[rng.choice(keys)]]) for _ in range(reps))
    return _fit([q for k in keys for q in units[k]]), b[int(0.025 * reps)], b[int(0.975 * reps) - 1], len(rows), len(keys)


def h4(args):
    """H4 and its explanation. For one complete PP attempt, the conflicts PP resolves equal the initial
    conflicts N0 plus the conflicts its replans add with the shortest paths of the drones still to be
    planned (an identity, tested in tests/test_cfmp.py). A run without restarts is one complete attempt, so
    its induced conflicts are resolved - N0; runs with restarts also count the conflicts of failed attempts."""
    rows = records(args.records or DATA / "runs.jsonl", limit=True)
    use = lambda p: [r for r in rows if r["planner"] == p and r["success"] and r["n0"] > 0 and r.get("resolved", 0) > 0]
    print("H4: slope of log(resolved) on log(N0), solved runs with N0 > 0, bootstrap over (cell, seed) maps")
    for p, sel in [("cbs", use("cbs")), ("pp-rr", use("pp-rr")),
                   ("pp-rr without restarts", [r for r in use("pp-rr") if r["restarts"] == 0]),
                   ("pp-rr with restarts", [r for r in use("pp-rr") if r["restarts"] > 0]),
                   ("pp-fixed", use("pp-fixed"))]:
        b, lo, hi, k, m = _slope(sel)
        print(f"  {p:<24} {b:.3f} [{lo:.3f}, {hi:.3f}]  ({k} runs, {m} maps)")
    free = [r for r in rows if r["planner"] in ("pp-rr", "pp-fixed") and r["success"] and r["restarts"] == 0 and r["n0"] > 0]
    print("Induced conflicts = resolved - N0 on solved runs without restarts (PP-RR and PP-fixed coincide there):")
    for n in sorted({r["n"] for r in free}):
        sel = [r for r in free if r["planner"] == "pp-rr" and r["n"] == n]
        ind = [r["resolved"] - r["n0"] for r in sel]
        print(f"  N={n:<4} {len(sel):3d} runs: median N0 {mr.median([r['n0'] for r in sel]):6.1f}, induced < 0 / = 0 / > 0 "
              f"on {sum(x < 0 for x in ind)} / {sum(x == 0 for x in ind)} / {sum(x > 0 for x in ind)}, "
              f"median induced {mr.median(ind):g}, sum induced / sum N0 {100 * sum(ind) / sum(r['n0'] for r in sel):+.2f} %")
    print("PP-RR restarts (solved runs):")
    for n in sorted({r["n"] for r in rows}):
        sel = [r for r in rows if r["planner"] == "pp-rr" and r["success"] and r["n"] == n]
        rr = [r["restarts"] for r in sel]
        ratio = [r["resolved"] / r["n0"] for r in sel if r["restarts"] > 0 and r["n0"] > 0]
        print(f"  N={n:<4} {len(sel)} solved, {sum(x > 0 for x in rr)} with restarts (median {mr.median(rr):g}, max {max(rr)})"
              + (f"; resolved/N0 on those: median {mr.median(ratio):.2f}" if ratio else ""))
    rz_path = DATA / "rz.jsonl"
    if rz_path.exists():
        rzr = [r for r in records(rz_path, limit=True) if r["planner"] == "pp-rr" and r["success"] and "induced" in r]
        free = [r for r in rzr if r["restarts"] == 0]
        print(f"Instrumented r_z study: identity resolved = N0 + induced holds on "
              f"{sum(r['resolved'] == r['n0'] + r['induced'] for r in free)}/{len(free)} solved PP-RR runs without restarts")
        for v in sorted({r["rz"] for r in rzr}):
            sel = [r for r in rzr if r["rz"] == v]
            fr = [r for r in sel if r["restarts"] == 0]
            ind = [r["induced"] for r in fr]
            pos = [r for r in sel if r["n0"] > 0 and r["resolved"] > 0]
            b, lo, hi, k, _ = _slope(pos)
            bf, lof, hif, kf, _ = _slope([r for r in pos if r["restarts"] == 0])
            print(f"  r_z={v}: slope all {b:.3f} [{lo:.3f}, {hi:.3f}] ({k} runs), without restarts {bf:.3f} "
                  f"[{lof:.3f}, {hif:.3f}] ({kf} runs); replans {sum(r['reroutes'] for r in fr)}, induced "
                  f"< 0 / = 0 / > 0 on {sum(x < 0 for x in ind)} / {sum(x == 0 for x in ind)} / {sum(x > 0 for x in ind)} runs, "
                  f"sum induced / sum N0 {100 * sum(ind) / max(1, sum(r['n0'] for r in fr)):+.2f} %")


NEEDED = re.compile(r"^NEEDED (\w+) (\S+) N=(\d+) seed=(\d+) stretch=(\S+)")


def dynamics(args):
    """Point-mass tracking study: violations at the planned speed and the stretch each profile needs."""
    path = Path(args.records or DATA / "dynamics.txt")
    text = open(path).read().splitlines()
    trials, needed = defaultdict(list), defaultdict(dict)
    names = {"line": "linear", "trap": "trapezoid", "refi": "refined"}
    for line in text:
        m = NEEDED.match(line)
        if m:
            needed[m[1]][(m[2], int(m[3]), int(m[4]))] = float(m[5]) if m[5][0].isdigit() else math.inf
            continue
        t = line.split()
        if len(t) == 11 and t[0] in names:
            st, w, dev, sep, bad, clr = float(t[4]), float(t[5]), float(t[6]), float(t[7]), int(t[8]), float(t[9])
            trials[(names[t[0]], t[1], int(t[2]), int(t[3]), st)].append((w, dev, sep, bad, clr))
    failed = [l for l in text if l.startswith("FAILED")]
    print(f"Tracking study ({path.name}): {len(failed)} instances without a plan in 120 s")
    R = 0.2
    for prof, inst in needed.items():
        at1 = [trials[(prof, *i, 1.0)] for i in inst]
        sep_v = sum(any(b > 0 for _, _, _, b, _ in tr) for tr in at1)
        clr_v = sum(any(c < R - 1e-9 for *_, c in tr) for tr in at1)
        any_v = sum(any(b > 0 or c < R - 1e-9 for _, _, _, b, c in tr) for tr in at1)
        dev = max(d for tr in at1 for _, d, *_ in tr)
        sep = min(s for tr in at1 for _, _, s, *_ in tr)
        clr = min(c for tr in at1 for *_, c in tr)
        v = sorted(inst.values())
        print(f"  {prof:<9} {len(inst)} instances; at the planned speed: violations on {any_v} (separation {sep_v}, "
              f"clearance {clr_v}), max deviation {dev:.3f} m, min ||E^-1 d|| {sep:.3f}, min clearance {clr:.3f} m; "
              f"needed stretch min {v[0]:.4f}, median {mr.median(v):.4f}, max {v[-1]:.4f}; "
              f"stretch 1 suffices on {sum(x == 1.0 for x in v)}")


STUDIES = {"eecbs": eecbs, "validation": validation, "rz": rz, "movingai": movingai, "trajectory": trajectory,
           "h4": h4, "dynamics": dynamics}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("study", choices=list(STUDIES) + ["all"])
    ap.add_argument("--latex")
    ap.add_argument("--records", help="read this file instead of the one in data/")
    a = ap.parse_args()
    if a.study == "all":
        if a.latex or a.records:
            sys.exit("--latex and --records apply to one study at a time")
        for name, fn in STUDIES.items():
            if name == "rz" and not (DATA / "rz.jsonl").exists():
                print("\n##### rz: data/rz.jsonl not found, skipped")
                continue
            print(f"\n##### {name}")
            fn(a)
    else:
        STUDIES[a.study](a)
