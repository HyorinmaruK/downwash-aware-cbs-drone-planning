"""Kappa sweep (Task D) and mechanism analysis (Task E), recomputed from run records.

    python analysis.py                              # print both analyses
    python analysis.py --figures figs/              # also write figs/fig-kappa.pdf and figs/fig-mech.pdf
    python analysis.py --sweep FILE --mech FILE     # other records

The sweep records (default data/sweep.jsonl, else results/sweep/sweep.jsonl) come from
`python -m cfmp.bench experiment-sweep.json`; the mechanism records (default data/mech.jsonl, else
results/mech/mech.jsonl) from `python -m cfmp.bench experiment-mech.json`. Both use the instrumented
CP-CBS (cluster sizes, phase times, phase at timeout). The "best plan" of the sweep is computed within
the sweep records only, so sweep rows never enter the main table of main_results.py.
Exits nonzero if a record is malformed or a plan failed the verifier.
"""
import argparse
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path

import main_results as mr

ROOT = Path(__file__).resolve().parent
KAPPAS = ["cpcbs1", "cpcbs2", "cpcbs4", "cpcbs8", "cpcbs16", "cpcbs32", "cpcbs-n"]
KX = {"cpcbs1": 1, "cpcbs2": 2, "cpcbs4": 4, "cpcbs8": 8, "cpcbs16": 16, "cpcbs32": 32}   # kappa=N plotted at N
med = mr.median


def first(*paths):
    return next((p for p in paths if p.exists()), None)


def tag(c):
    return f"{c[0]}-{round(100 * c[1])}"


# ----------------------------------------------------------------------------- Task D: kappa sweep
def sweep_report(s):
    L = [f"KAPPA SWEEP: {len(s.run)} runs, {len(s.instances)} instances, cells {[tag(c) for c in s.cells]}, N {s.ns}",
         "(best plan = lowest SOC found by any planner in the sweep records; every failure counts as 60 s)", ""]
    L.append("planner        N   solved%  [Wilson 95%]  med time(s)  med excess%  med cert.gap%  cert.optimal%  timeouts  no-plan")
    for p in s.planners:
        for n in s.ns:
            inst = s.select(n=n)
            runs = [s.get(p, i) for i in inst]
            k = sum(r["success"] for r in runs)
            lo, hi = mr.wilson(k, len(inst))
            gaps = [mr.gap(r) for r in runs if r["success"]]
            L.append(f"{mr.LABEL[p]:<12} {n:>4}   {100 * k / len(inst):5.0f}  [{100 * lo:3.0f},{100 * hi:4.0f}]   "
                     f"{med([s.time(p, i) for i in inst]):10.2f}  {mr.fmt(med(s.excess(p, inst)), 2):>10}  "
                     f"{mr.fmt(med(gaps), 2):>12}  {mr.fmt(100 * sum(g < 1e-9 for g in gaps) / len(gaps) if gaps else None, 0):>12}"
                     f"  {sum(r.get('reason') == 'timeout' for r in runs):>8}  {sum(r.get('reason') == 'no plan' for r in runs):>7}"
                     f"  (pruned {sum((p, i) not in s.run for i in inst)})")
    L.append("")
    # Proposition 1(b) in the benchmark: kappa=1 against PP-RR on the same seeds
    if {"cpcbs1", "pp-rr"} <= set(s.planners):
        same, diff, both_fail, n_all = 0, [], 0, 0
        for i in s.instances:
            a, b = s.get("cpcbs1", i), s.get("pp-rr", i)
            n_all += 1
            if not a["success"] and not b["success"]:
                both_fail += 1
            elif a["success"] and b["success"] and all(a[k] == b[k] for k in ("soc", "resolved", "restarts", "makespan_s", "length_m")):
                same += 1
            else:
                diff.append((tag(i[:2]), i[2], i[3], a.get("reason"), b.get("reason"), a.get("soc"), b.get("soc")))
        L.append(f"Prop. 1(b) check, kappa=1 vs PP-RR: identical SOC/resolved/restarts/makespan/length on {same} of {n_all} "
                 f"instances, both failed on {both_fail}, differ on {len(diff)}")
        for d in diff:
            L.append(f"   differs: {d}")
    # kappa = N: optimal or timeout
    if "cpcbs-n" in s.planners:
        for n in s.ns:
            runs = [s.get("cpcbs-n", i) for i in s.select(n=n)]
            opt = sum(r["success"] and r["soc"] == r["lb"] for r in runs)
            sub = sum(r["success"] and r["soc"] != r["lb"] for r in runs)
            pruned = sum(("cpcbs-n", i) not in s.run for i in s.select(n=n))
            to = sum(r.get("reason") == "timeout" for r in runs)
            agree = sum(1 for i in s.select(n=n) if s.get("cpcbs-n", i)["success"] and s.get("cbs", i)["success"]
                        and s.get("cpcbs-n", i)["soc"] == s.get("cbs", i)["soc"])
            bothok = sum(1 for i in s.select(n=n) if s.get("cpcbs-n", i)["success"] and s.get("cbs", i)["success"])
            L.append(f"kappa=N, N={n}: certified optimal {opt}, solved but not certified {sub}, timeout {to}, pruned {pruned}, "
                     f"other failures {len(runs) - opt - sub - to - pruned}; equals CBS SOC on {agree}/{bothok} solved by both; "
                     f"solves {sum(1 for i in s.select(n=n) if s.get('cpcbs-n', i)['success'] and not s.get('cbs', i)['success'])} "
                     f"that CBS fails, CBS solves {sum(1 for i in s.select(n=n) if s.get('cbs', i)['success'] and not s.get('cpcbs-n', i)['success'])} that it fails")
    L.append("")
    # monotonicity of cost in kappa
    ks = [k for k in KAPPAS if k in s.planners]
    L.append("Cost against kappa: median excess (%) per N; then pairwise on instances both solve, "
             "count of instances where the larger kappa costs more / less / same")
    for n in s.ns:
        inst = s.select(n=n)
        L.append(f"  N={n:<4} " + "  ".join(f"{mr.LABEL[k].split()[-1]}:{mr.fmt(med(s.excess(k, inst)), 2)}" for k in ks))
        for a, b in zip(ks, ks[1:]):
            both = [i for i in inst if s.get(a, i)["success"] and s.get(b, i)["success"]]
            up = sum(s.get(b, i)["soc"] > s.get(a, i)["soc"] for i in both)
            down = sum(s.get(b, i)["soc"] < s.get(a, i)["soc"] for i in both)
            L.append(f"      {mr.LABEL[a].split()[-1]:>4} -> {mr.LABEL[b].split()[-1]:<4}: more {up:3d}  less {down:3d}  same {len(both) - up - down:3d}")
    L.append("")
    L.append(f"N={max(s.ns)} per cell: solved % / median excess %")
    for c in s.cells:
        inst = s.select(n=max(s.ns), cell=c)
        if not inst:
            continue
        L.append(f"  {tag(c):<13}" + "".join(f" {mr.LABEL[p].replace('CP-CBS ', ''):>5}:{100 * s.success(p, inst):3.0f}/{mr.fmt(med(s.excess(p, inst)), 2):>5}"
                                              for p in s.planners))
    # cluster sizes and phase share, from the instrumented sweep runs
    L.append("")
    L.append("Sweep, CP-CBS end of Phase 1 (solved runs): median max cluster, share of runs whose max cluster equals kappa, "
             "share with conflicts left by the cap / by failed merges, median Phase-1 share of runtime")
    for p in ks:
        for n in s.ns:
            rs = [r for r in s.solved(p, s.select(n=n)) if "max_cluster" in r]
            if not rs:
                continue
            k = n if p == "cpcbs-n" else KX[p]
            L.append(f"  {mr.LABEL[p]:<12} N={n:<4} max {med([r['max_cluster'] for r in rs]):5.1f}  at cap "
                     f"{100 * sum(r['max_cluster'] == k for r in rs) / len(rs):4.0f}%  left-cap "
                     f"{100 * sum(r['left_cap'] > 0 for r in rs) / len(rs):4.0f}%  left-failed "
                     f"{100 * sum(r['left_failed'] > 0 for r in rs) / len(rs):4.0f}%  phase1 "
                     f"{100 * med([r['t_phase1'] / r['time_s'] for r in rs if r['time_s'] > 0]):4.0f}%  ({len(rs)})")
    return L


def kappa_figure(s, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "sans-serif", "pdf.fonttype": 42, "font.size": 8, "axes.labelsize": 8,
                         "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.linewidth": 0.6,
                         "lines.linewidth": 1.2, "lines.markersize": 3.5, "axes.spines.top": False, "axes.spines.right": False})
    ks = [k for k in KAPPAS if k in s.planners]
    xpos = list(range(len(ks)))
    xlab = [mr.LABEL[k].split("=")[-1] for k in ks]
    colors = ["#E69F00", "#56B4E9", "#009E73", "#0072B2", "#D55E00", "#CC79A7"]
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.25), constrained_layout=True)
    for c, n in zip(colors, s.ns):
        inst = s.select(n=n)
        rate = [100 * s.success(k, inst) for k in ks]
        cost = [med(s.excess(k, inst)) for k in ks]
        time_ = [med([s.time(k, i) for i in inst]) for k in ks]
        for ax, y in zip(axes, (rate, cost, time_)):
            ax.plot(xpos, y, color=c, marker="o", label=f"N={n}")
        for ref, ls in (("pp-rr", ":"), ("ecbs", "--")):
            if ref in s.planners and n == max(s.ns):
                axes[0].axhline(100 * s.success(ref, inst), color=c, ls=ls, lw=0.8)
                axes[1].axhline(med(s.excess(ref, inst)), color=c, ls=ls, lw=0.8)
                axes[2].axhline(med([s.time(ref, i) for i in inst]), color=c, ls=ls, lw=0.8)
    for ax, lab in zip(axes, ("Instances solved (%)", "Cost above best plan (%)", "Runtime (s)")):
        ax.set_xticks(xpos, xlab)
        ax.set_xlabel(r"Cluster cap $\kappa_{\max}$")
        ax.set_ylabel(lab)
        ax.grid(True, linewidth=0.4, alpha=0.35)
    axes[2].set_yscale("log")
    for ax, t in zip(axes, "abc"):
        ax.text(-0.22, 1.02, f"({t})", transform=ax.transAxes, fontweight="bold", fontsize=8)
    h, l = axes[0].get_legend_handles_labels()
    from matplotlib.lines import Line2D
    h += [Line2D([], [], color="k", ls=":", lw=0.8), Line2D([], [], color="k", ls="--", lw=0.8)]
    l += [f"PP-RR, N={max(s.ns)}", f"ECBS, N={max(s.ns)}"]
    fig.legend(h, l, loc="lower center", ncol=len(l), bbox_to_anchor=(0.5, -0.12), frameon=False)
    fig.savefig(path, bbox_inches="tight")


# ----------------------------------------------------------------------------- Task E: mechanism
def mech_report(m, main):
    L = [f"MECHANISM: {len(m.run)} runs, {len(m.instances)} instances, cells {len(m.cells)}, planners {m.planners}", ""]
    # reproducibility of the released CP-CBS runs (search is deterministic; only timing differs)
    L.append("Agreement with data/runs.jsonl on the same (planner, instance): same success / same SOC when both solved")
    for p in m.planners:
        keys = [i for i in m.instances if (p, i) in main.run or (p, i) in m.run]
        ss = sum(m.get(p, i)["success"] == main.get(p, i)["success"] for i in keys)
        both = [i for i in keys if m.get(p, i)["success"] and main.get(p, i)["success"]]
        soc = sum(m.get(p, i)["soc"] == main.get(p, i)["soc"] for i in both)
        flips = Counter((main.get(p, i)["success"], m.get(p, i)["success"]) for i in keys if m.get(p, i)["success"] != main.get(p, i)["success"])
        L.append(f"  {mr.LABEL[p]:<12} success agrees {ss}/{len(keys)}, SOC agrees {soc}/{len(both)}; "
                 f"flips (released->rerun): solved->failed {flips[(True, False)]}, failed->solved {flips[(False, True)]}")
    L.append("")
    L.append("Per planner and N (solved runs): median merges, failed merges, restarts, resolved, N0, resolved/N0; "
             "share with >=1 failed merge, >=1 restart")
    for p in m.planners:
        for n in m.ns:
            rs = m.solved(p, m.select(n=n))
            if not rs:
                continue
            ratio = [r["resolved"] / r["n0"] for r in rs if r["n0"] > 0]
            L.append(f"  {mr.LABEL[p]:<12} N={n:<4} {med([r['merges'] for r in rs]):6.1f} {med([r['failed_merges'] for r in rs]):4.1f} "
                     f"{med([r['restarts'] for r in rs]):4.1f} {med([r['resolved'] for r in rs]):8.1f} {med([r['n0'] for r in rs]):7.1f} "
                     f"{mr.fmt(med(ratio), 2):>6}   {100 * sum(r['failed_merges'] > 0 for r in rs) / len(rs):4.0f}% "
                     f"{100 * sum(r['restarts'] > 0 for r in rs) / len(rs):4.0f}%  ({len(rs)} runs)")
    n = max(m.ns)
    L.append("")
    L.append(f"N={n}, end of Phase 1 (runs that reached Phase 2, solved or not): cluster sizes")
    for p in m.planners:
        k = KX[p]
        rs = [m.get(p, i) for i in m.select(n=n) if "cluster_sizes" in m.get(p, i)]
        if not rs:
            continue
        drones = Counter()
        for r in rs:
            for c in r["cluster_sizes"]:
                drones[c] += c
        tot = sum(drones.values())
        L.append(f"  {mr.LABEL[p]:<12} {len(rs)} runs; median max cluster {med([r['max_cluster'] for r in rs]):.1f}; "
                 f"max cluster = cap in {100 * sum(r['max_cluster'] == k for r in rs) / len(rs):.0f}%; "
                 f"conflicts left by the cap in {100 * sum(r['left_cap'] > 0 for r in rs) / len(rs):.0f}% "
                 f"(median {med([r['left_cap'] for r in rs]):.1f} pairs), by failed merges in "
                 f"{100 * sum(r['left_failed'] > 0 for r in rs) / len(rs):.0f}%; "
                 f"share of drones in singletons {100 * drones[1] / tot:.0f}%, in clusters at the cap {100 * drones[k] / tot:.0f}%")
        L.append("      drones by cluster size: " + ", ".join(f"{c}:{100 * drones[c] / tot:.1f}%" for c in sorted(drones)))
    L.append("")
    L.append("Runtime split (solved runs): median share of runtime in setup (heuristics, shortest paths), Phase 1, Phase 2")
    for p in m.planners:
        for n in m.ns:
            rs = [r for r in m.solved(p, m.select(n=n)) if r["time_s"] > 0 and "t_phase1" in r]
            if rs:
                L.append(f"  {mr.LABEL[p]:<12} N={n:<4} setup {100 * med([r['t_setup'] / r['time_s'] for r in rs]):4.0f}%  "
                         f"phase1 {100 * med([r['t_phase1'] / r['time_s'] for r in rs]):4.0f}%  "
                         f"phase2 {100 * med([r['t_phase2'] / r['time_s'] for r in rs]):4.0f}%   "
                         f"(medians {med([r['t_setup'] for r in rs]):.2f} / {med([r['t_phase1'] for r in rs]):.2f} / {med([r['t_phase2'] for r in rs]):.2f} s)")
    L.append("")
    L.append(f"Failure taxonomy at N={n} (all failed runs, pooled): where the 60 s ran out")
    for p in m.planners:
        fails = [(i, m.get(p, i)) for i in m.select(n=n) if not m.get(p, i)["success"]]
        cnt = Counter(("pruned" if (p, i) not in m.run else r.get("timeout_phase", r.get("reason"))) for i, r in fails)
        L.append(f"  {mr.LABEL[p]:<12} {len(fails)} failures: " + ", ".join(f"{k} {v}" for k, v in sorted(cnt.items())))
        p2 = [r for _, r in fails if r.get("timeout_phase") == "phase2"]
        if p2:
            L.append(f"      of the Phase-2 timeouts: median restarts {med([r.get('restarts', 0) for r in p2]):.0f}, "
                     f"with failed merges {sum(r.get('failed_merges', 0) > 0 for r in p2)}, with conflicts left by failed merges "
                     f"{sum(r.get('left_failed', 0) > 0 for r in p2)}, left by the cap {sum(r.get('left_cap', 0) > 0 for r in p2)}")
    # failure analysis in the cells where k=8 loses to ECBS in the released study
    lose = [c for c in main.cells if any(mr.dominates(main, b, "cpcbs8", main.select(n=n, cell=c))
                                         for b in mr.BASELINES if b in main.planners)]
    L.append("")
    L.append(f"Failure analysis, CP-CBS k=8 at N={n} in the cells where a baseline dominates it in data/runs.jsonl: "
             + ", ".join(tag(c) for c in lose))
    for c in lose:
        inst = main.select(n=n, cell=c)
        if not m.select(n=n, cell=c):
            L.append(f"  {tag(c)}: no mechanism records yet")
            continue
        rel = [i for i in inst if not main.get("cpcbs8", i)["success"]]
        L.append(f"  {tag(c)}: released k=8 failures on seeds {[i[3] for i in rel]}; ECBS failures on seeds "
                 f"{[i[3] for i in inst if not main.get('ecbs', i)['success']]}")
        for i in rel:
            r = m.get("cpcbs8", i)
            L.append(f"     seed {i[3]}: rerun {'solved' if r['success'] else r.get('timeout_phase', r.get('reason'))}, "
                     f"merges {r.get('merges', '-')}, failed merges {r.get('failed_merges', '-')}, restarts {r.get('restarts', '-')}, "
                     f"left by cap {r.get('left_cap', '-')}, left by failed merges {r.get('left_failed', '-')}, "
                     f"max cluster {r.get('max_cluster', '-')}")
        # cost side of the loss: where both solve, k=8 against ECBS
        both = [i for i in inst if main.get("cpcbs8", i)["success"] and main.get("ecbs", i)["success"]]
        L.append(f"     cost on {len(both)} instances both solve: median k=8 excess {mr.fmt(med([100 * (main.get('cpcbs8', i)['soc'] / main.best[i] - 1) for i in both]), 2)}"
                 f" vs ECBS {mr.fmt(med([100 * (main.get('ecbs', i)['soc'] / main.best[i] - 1) for i in both]), 2)}")
    return L


def mech_figure(m, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "sans-serif", "pdf.fonttype": 42, "font.size": 8, "axes.labelsize": 8,
                         "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.linewidth": 0.6,
                         "axes.spines.top": False, "axes.spines.right": False})
    n = max(m.ns)
    colors = {"cpcbs4": "#CC79A7", "cpcbs8": "#0072B2", "cpcbs16": "#009E73"}
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.25), constrained_layout=True)
    # (a) share of drones by cluster size at N=128
    sizes = list(range(1, 17))
    w = 0.27
    for k, p in enumerate(m.planners):
        drones = Counter()
        for i in m.select(n=n):
            for c in m.get(p, i).get("cluster_sizes", []):
                drones[c] += c
        tot = sum(drones.values()) or 1
        axes[0].bar([x + (k - 1) * w for x in sizes], [100 * drones[x] / tot for x in sizes], w,
                    color=colors[p], label=mr.LABEL[p].replace("k=", "κ="))
    axes[0].set_xlabel(f"Cluster size (N={n})")
    axes[0].set_ylabel("Drones in clusters of this size (%)")
    axes[0].set_xticks([1, 2, 4, 8, 12, 16])
    axes[0].legend(frameon=False)
    # (b) runtime split for kappa=8 by N
    p = "cpcbs8"
    parts = {"setup": [], "Phase 1": [], "Phase 2": []}
    for nn in m.ns:
        rs = [r for r in m.solved(p, m.select(n=nn)) if r["time_s"] > 0 and "t_phase1" in r]
        tot = sum(r["time_s"] for r in rs) or 1
        parts["setup"].append(100 * sum(r["t_setup"] for r in rs) / tot)
        parts["Phase 1"].append(100 * sum(r["t_phase1"] for r in rs) / tot)
        parts["Phase 2"].append(100 * sum(r["t_phase2"] for r in rs) / tot)
    bottom = [0.0] * len(m.ns)
    for (lab, ys), col in zip(parts.items(), ("#BBBBBB", "#0072B2", "#E69F00")):
        axes[1].bar(range(len(m.ns)), ys, bottom=bottom, color=col, label=lab)
        bottom = [a + b for a, b in zip(bottom, ys)]
    axes[1].set_xticks(range(len(m.ns)), [str(x) for x in m.ns])
    axes[1].set_xlabel("Drones N (κ=8, solved runs)")
    axes[1].set_ylabel("Share of total runtime (%)")
    axes[1].legend(frameon=False, fontsize=6)
    # (c) failure taxonomy at N=128
    cats = ["setup", "phase1-detect", "phase1-merge", "phase2", "pruned"]
    for k, p in enumerate(m.planners):
        cnt = Counter()
        for i in m.select(n=n):
            r = m.get(p, i)
            if not r["success"]:
                cnt["pruned" if (p, i) not in m.run else r.get("timeout_phase", r.get("reason"))] += 1
        axes[2].bar([x + (k - 1) * w for x in range(len(cats))], [cnt[c] for c in cats], w, color=colors[p],
                    label=mr.LABEL[p].replace("k=", "κ="))
    axes[2].set_xticks(range(len(cats)), ["setup", "P1 detect", "P1 merge", "Phase 2", "pruned"], rotation=20)
    axes[2].set_ylabel(f"Failed runs at N={n}")
    for ax, t in zip(axes, "abc"):
        ax.text(-0.22, 1.02, f"({t})", transform=ax.transAxes, fontweight="bold", fontsize=8)
    fig.savefig(path, bbox_inches="tight")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sweep", type=Path)
    ap.add_argument("--mech", type=Path)
    ap.add_argument("--figures", type=Path, help="directory for fig-kappa.pdf and fig-mech.pdf")
    ap.add_argument("--out", type=Path, help="also write the printed report to this file")
    args = ap.parse_args()
    text = []
    sp = args.sweep or first(ROOT / "data" / "sweep.jsonl", ROOT / "results" / "sweep" / "sweep.jsonl")
    mp = args.mech or first(ROOT / "data" / "mech.jsonl", ROOT / "results" / "mech" / "mech.jsonl")
    if sp:
        s = mr.Study(mr.load(sp))
        text += [f"[{sp.relative_to(ROOT) if sp.is_relative_to(ROOT) else sp}]"] + sweep_report(s) + [""]
        if args.figures:
            kappa_figure(s, args.figures / "fig-kappa.pdf")
    if mp:
        m = mr.Study(mr.load(mp))
        main_ = mr.Study(mr.load(ROOT / "data" / "runs.jsonl"))
        text += [f"[{mp.relative_to(ROOT) if mp.is_relative_to(ROOT) else mp}]"] + mech_report(m, main_)
        if args.figures:
            mech_figure(m, args.figures / "fig-mech.pdf")
    if not text:
        raise SystemExit("no sweep or mechanism records found")
    print("\n".join(text))
    if args.out:
        args.out.write_text("\n".join(text) + "\n")


if __name__ == "__main__":
    main()
