"""Main results of the study, recomputed from the run records.

    python main_results.py                       # print the tables and hypothesis checks
    python main_results.py --figure results.pdf  # also draw the main figure (needs matplotlib)
    python main_results.py --latex table.tex     # also write the LaTeX table of the paper
    python main_results.py --runs FILE.jsonl     # use other records, e.g. results/runs.jsonl

The records are the output of `python -m cfmp.bench`, one JSON object per run.
Without --runs the first of data/runs.jsonl, results/runs.jsonl and
data/pilot-runs.jsonl that exists is used. A run succeeds if it returns a
verified plan within the 60 s limit; a plan returned after the limit counts as
a failure. Every failure, including a run skipped by the pruning rule of the
benchmark and a prioritized planner that stops early without a plan, counts
as the full 60 s in the run-time medians. Certified gaps are computed from the
unrounded SOC and LB1 of each record. Exits nonzero if a record is malformed or
a returned plan failed the verifier.
"""
import argparse
import json
import math
import random
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CANDIDATES = [ROOT / "data" / "runs.jsonl", ROOT / "results" / "runs.jsonl", ROOT / "data" / "pilot-runs.jsonl"]
PLANNERS = ["pp-fixed", "pp-rr", "cbs", "ecbs", "eecbs", "cpcbs1", "cpcbs2", "cpcbs4", "cpcbs8", "cpcbs16", "cpcbs32", "cpcbs-n"]
LABEL = {"pp-fixed": "PP-fixed", "pp-rr": "PP-RR", "cbs": "CBS", "ecbs": "ECBS", "eecbs": "EECBS",
         **{f"cpcbs{k}": f"CP-CBS k={k}" for k in (1, 2, 4, 8, 16, 32)}, "cpcbs-n": "CP-CBS k=N"}
TEX = {**LABEL, **{f"cpcbs{k}": rf"CP-CBS ($\kappa_{{\max}}{{=}}{k}$)" for k in (1, 2, 4, 8, 16, 32)},
       "cpcbs-n": r"CP-CBS ($\kappa_{\max}{=}N$, $B{=}\infty$)"}
BASELINES = ["pp-fixed", "pp-rr", "cbs", "ecbs"]
TIME_LIMIT = 60.0


def within_limit(r):
    """A run that returned its plan after the 60 s limit counts as a failure."""
    return {**r, "success": False, "reason": "timeout"} if r["success"] and r["time_s"] > TIME_LIMIT else r


def load(path):
    rows = []
    for k, line in enumerate(open(path), 1):
        r = json.loads(line)
        missing = {"family", "density", "planner", "n", "seed", "success", "time_s", "n0"} - r.keys()
        if missing or (r["success"] and not {"soc", "lb0"} <= r.keys()):
            sys.exit(f"{path}:{k}: malformed record")
        if r.get("invalid"):
            sys.exit(f"{path}:{k}: a plan failed the verifier")
        rows.append(within_limit(r))
    return rows


class Study:
    """Runs indexed by planner and instance (family, density, n, seed)."""

    def __init__(self, rows):
        self.planners = [p for p in PLANNERS if any(r["planner"] == p for r in rows)]
        self.run = {(r["planner"], (r["family"], r["density"], r["n"], r["seed"])): r for r in rows}
        self.instances = sorted({k[1] for k in self.run})
        self.cells = sorted({i[:2] for i in self.instances})
        self.ns = sorted({i[2] for i in self.instances})
        self.n0 = {(r["family"], r["density"], r["n"], r["seed"]): r["n0"] for r in rows}
        self.best = {}                                   # lowest sum of costs found for each instance
        for (p, i), r in self.run.items():
            if r["success"]:
                self.best[i] = min(self.best.get(i, r["soc"]), r["soc"])

    def get(self, p, i):
        """The run of planner p on instance i; a pruned run is a failure at the time limit."""
        return self.run.get((p, i), {"success": False, "time_s": TIME_LIMIT})

    def time(self, p, i):
        """Run time of planner p on instance i for the medians: every failure counts as the time limit."""
        r = self.get(p, i)
        return r["time_s"] if r["success"] else TIME_LIMIT

    def select(self, n=None, family=None, cell=None):
        return [i for i in self.instances if (n is None or i[2] == n) and (family is None or i[0] == family)
                and (cell is None or i[:2] == cell)]

    def success(self, p, inst):
        return sum(self.get(p, i)["success"] for i in inst) / len(inst)

    def solved(self, p, inst):
        return [self.get(p, i) for i in inst if self.get(p, i)["success"]]

    def excess(self, p, inst):
        """Sum of costs above the best plan found by any planner, in percent."""
        return [100 * (self.get(p, i)["soc"] / self.best[i] - 1) for i in inst if self.get(p, i)["success"]]


def gap(r):
    """Certified gap SOC / LB1 - 1 of a solved CP-CBS run in percent, from the unrounded values."""
    return 100 * (r["soc"] / r["lb"] - 1)


def median(xs):
    return statistics.median(xs) if xs else float("nan")


def quartiles(xs):
    return statistics.quantiles(xs, n=4)[::2] if len(xs) > 1 else [median(xs)] * 2


def wilson(k, n, z=1.96):
    """95 % Wilson score interval of a success rate k / n."""
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def fmt(x, digits=1):
    return "-" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{digits}f}"


def by_size(s):
    lines = ["Pooled over all cells: solved (%), median time (s), median excess cost over the best plan (%)",
             f"{'planner':<12}" + "".join(f"{f'N={n}':>22}" for n in s.ns)]
    for p in s.planners:
        cells = []
        for n in s.ns:
            inst = s.select(n=n)
            times = [s.time(p, i) for i in inst]
            cells.append(f"{100 * s.success(p, inst):>6.0f} {median(times):>7.2f} {median(s.excess(p, inst)):>6.2f}")
        lines.append(f"{LABEL[p]:<12}" + "".join(f"{c:>22}" for c in cells))
    return lines


def by_family(s, n):
    lines = [f"N={n} by map family: solved (%), median time (s), median excess (%), median certified gap (%)"]
    for family in sorted({c[0] for c in s.cells}):
        inst = s.select(n=n, family=family)
        lines.append(f"  {family} ({len(inst)} instances)")
        for p in s.planners:
            gaps = [gap(r) for r in s.solved(p, inst) if "lb" in r]
            lines.append(f"    {LABEL[p]:<12} {100 * s.success(p, inst):>5.0f} "
                         f"{median([s.time(p, i) for i in inst]):>7.2f} "
                         f"{fmt(median(s.excess(p, inst)), 2):>6} {fmt(median(gaps), 2):>6}")
    return lines


def certificates(s):
    """How often CP-CBS proves its own plan optimal, where CBS did and did not finish."""
    lines = ["CP-CBS certified gap SOC/LB1 - 1 (%): median, max, share certified optimal; on instances CBS failed"]
    for p in [q for q in s.planners if q.startswith("cpcbs")]:
        for n in s.ns:
            inst = s.select(n=n)
            gaps = [gap(r) for r in s.solved(p, inst) if "lb" in r]
            hard = [i for i in inst if not s.get("cbs", i)["success"] and "lb" in s.get(p, i)]
            hard_gaps = [gap(s.get(p, i)) for i in hard]
            if gaps:
                lines.append(f"  {LABEL[p]:<12} N={n:<4} {median(gaps):6.2f} {max(gaps):6.2f} "
                             f"{100 * sum(g < 1e-9 for g in gaps) / len(gaps):5.0f}%   CBS failed on {len(hard)}: "
                             f"median {fmt(median(hard_gaps), 2)}, certified optimal {sum(g < 1e-9 for g in hard_gaps)}")
    return lines


def n50(s, p, cell):
    """Smallest N at which planner p solves under half of a cell's instances (inf if none)."""
    return next((n for n in s.ns if s.success(p, s.select(n=n, cell=cell)) < 0.5), math.inf)


def dominates(s, a, b, inst):
    """a dominates b: success and median cost on the instances both solve no worse, one strictly better."""
    both = [i for i in inst if s.get(a, i)["success"] and s.get(b, i)["success"]]
    if not both:
        return s.success(a, inst) > s.success(b, inst)
    sa, sb = s.success(a, inst), s.success(b, inst)
    ca, cb = median([s.get(a, i)["soc"] / s.best[i] for i in both]), median([s.get(b, i)["soc"] / s.best[i] for i in both])
    return sa >= sb and ca <= cb and (sa > sb or ca < cb)


def slope_ci(pairs, rng, reps=2000):
    """Least-squares slope of log(y) on log(x) with a bootstrap 95 % interval."""
    def fit(ps):
        xs, ys = [math.log(x) for x, _ in ps], [math.log(y) for _, y in ps]
        mx, my = statistics.fmean(xs), statistics.fmean(ys)
        sxx = sum((x - mx) ** 2 for x in xs)
        return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx if sxx else float("nan")
    boots = sorted(fit([rng.choice(pairs) for _ in pairs]) for _ in range(reps))
    return fit(pairs), boots[int(0.025 * reps)], boots[int(0.975 * reps) - 1]


def hypotheses(s):
    lines, rng = ["Pre-registered hypotheses (appendix of the paper)"], random.Random(0)
    if {"cbs", "ecbs", "pp-rr"} <= set(s.planners):
        held = sum(n50(s, "cbs", c) <= n50(s, "ecbs", c) <= n50(s, "pp-rr", c) and n50(s, "cbs", c) < n50(s, "pp-rr", c)
                   for c in s.cells)
        lines.append(f"H1  N50(CBS) <= N50(ECBS) <= N50(PP-RR), CBS strictly below PP-RR: {held}/{len(s.cells)} cells; "
                     + ", ".join(f"{c[0]}-{round(100 * c[1])}: " + "/".join(str(n50(s, p, c)) for p in ("cbs", "ecbs", "pp-rr"))
                                 for c in s.cells))
    rows = [f"{c[0]}-{round(100 * c[1])}: " + " ".join(fmt(median([r["soc_ratio"] for r in s.solved("pp-rr", s.select(n=n, cell=c))]), 3)
                                                         for n in s.ns) for c in s.cells]
    lines.append("H2  PP-RR median SOC/LB0 by N per cell: " + "; ".join(rows))
    if "cpcbs8" in s.planners:
        for n in [n for n in s.ns if n >= 16]:
            free = sum(not any(dominates(s, b, "cpcbs8", s.select(n=n, cell=c)) for b in BASELINES if b in s.planners)
                       for c in s.cells)
            lines.append(f"H3  N={n}: CP-CBS k=8 not dominated in {free}/{len(s.cells)} cells")
    for p in ("cbs", "pp-rr"):
        pairs = [(s.n0[i], r["resolved"]) for i in s.instances for r in [s.get(p, i)]
                 if r["success"] and s.n0[i] > 0 and r.get("resolved", 0) > 0]
        if len(pairs) > 2:
            b, lo, hi = slope_ci(pairs, rng)
            lines.append(f"H4  {LABEL[p]}: slope of log(resolved) on log(N0) = {b:.2f} [{lo:.2f}, {hi:.2f}] ({len(pairs)} runs)")
    return lines


def wilson_table(s):
    """Pooled success rate with its 95 % Wilson interval, for the interval-overlap caution."""
    lines = ["Pooled success (%) with 95 % Wilson interval [lo, hi]"]
    for p in s.planners:
        cells = []
        for n in s.ns:
            inst = s.select(n=n)
            k = sum(s.get(p, i)["success"] for i in inst)
            lo, hi = wilson(k, len(inst))
            cells.append(f"N={n}: {100 * k / len(inst):.0f} [{100 * lo:.0f}, {100 * hi:.0f}]")
        lines.append(f"  {LABEL[p]:<12} " + "  ".join(cells))
    return lines


def by_cell(s, n, planners=("pp-rr", "cbs", "ecbs", "cpcbs4", "cpcbs8", "cpcbs16")):
    """Per-cell success and median excess at team size n."""
    planners = [p for p in planners if p in s.planners]
    lines = [f"N={n} per cell: solved (%), median excess over the best plan (%)",
             f"  {'cell':<13}" + "".join(f"{LABEL[p]:>18}" for p in planners)]
    for c in s.cells:
        inst = s.select(n=n, cell=c)
        lines.append(f"  {c[0]}-{round(100 * c[1]):<{12 - len(c[0])}}" + "".join(
            f"{100 * s.success(p, inst):>10.0f} {fmt(median(s.excess(p, inst)), 2):>7}" for p in planners))
    return lines


def dominance_detail(s, a="cpcbs8"):
    """Which baselines dominate planner a, cell by cell (the H3 losses)."""
    lines = [f"H3 detail: baselines that dominate {LABEL[a]} (cell: baselines)"]
    for n in [n for n in s.ns if n >= 16]:
        losses = []
        for c in s.cells:
            by = [LABEL[b] for b in BASELINES if b in s.planners and dominates(s, b, a, s.select(n=n, cell=c))]
            if by:
                losses.append(f"{c[0]}-{round(100 * c[1])}: {'/'.join(by)}")
        lines.append(f"  N={n}: " + ("; ".join(losses) if losses else "none"))
    return lines


def _units(s):
    """Resampling units of the paired bootstrap: one (family, density, seed) map with its nested instances."""
    return sorted({(i[0], i[1], i[3]) for i in s.instances})


def paired_bootstrap(s, a="cpcbs8", reps=2000, seed=0):
    """Paired bootstrap of a against each baseline at each N, resampling the 90 (cell, seed) maps.
    Success difference (percentage points) and median paired cost difference (percent of the best plan)
    on the instances both solve, with 95 % percentile intervals; * marks intervals that exclude zero."""
    rng = random.Random(seed)
    units = _units(s)
    lines = [f"Paired bootstrap, {LABEL[a]} minus baseline, {reps} resamples of the {len(units)} (cell, seed) maps;",
             "  success difference (pp) [95 % CI], median paired cost difference (% of best plan) [95 % CI]; * = CI excludes 0"]
    for n in [n for n in s.ns if n >= 16]:
        for b in [b for b in BASELINES if b in s.planners]:
            inst = {u: (u[0], u[1], n, u[2]) for u in units}

            def stats(sample):
                ii = [inst[u] for u in sample]
                ds = 100 * (sum(s.get(a, i)["success"] for i in ii) - sum(s.get(b, i)["success"] for i in ii)) / len(ii)
                both = [i for i in ii if s.get(a, i)["success"] and s.get(b, i)["success"]]
                dc = median([100 * (s.get(a, i)["soc"] - s.get(b, i)["soc"]) / s.best[i] for i in both])
                return ds, dc
            ds0, dc0 = stats(units)
            boots = [stats([rng.choice(units) for _ in units]) for _ in range(reps)]
            sd = sorted(x for x, _ in boots)
            sc = sorted(y for _, y in boots if not math.isnan(y))
            lo_s, hi_s = sd[int(0.025 * reps)], sd[int(0.975 * reps) - 1]
            lo_c, hi_c = sc[int(0.025 * len(sc))], sc[int(0.975 * len(sc)) - 1]
            star = lambda lo, hi: "*" if lo > 0 or hi < 0 else " "
            lines.append(f"  N={n:<4} vs {LABEL[b]:<9} success {ds0:+6.1f} [{lo_s:+6.1f}, {hi_s:+6.1f}]{star(lo_s, hi_s)}"
                         f"  cost {dc0:+6.2f} [{lo_c:+6.2f}, {hi_c:+6.2f}]{star(lo_c, hi_c)}")
    return lines


def cell_bootstrap(s, n, a="cpcbs8", b="ecbs", reps=2000, seed=0):
    """Per-cell paired bootstrap over the 10 seeds of the success difference (exploratory, uncorrected)."""
    rng = random.Random(seed)
    lines = [f"N={n} per cell, {LABEL[a]} minus {LABEL[b]} success (pp), paired bootstrap over seeds [95 % CI] (exploratory)"]
    for c in s.cells:
        inst = s.select(n=n, cell=c)
        diff = lambda ii: 100 * sum(s.get(a, i)["success"] - s.get(b, i)["success"] for i in ii) / len(ii)
        boots = sorted(diff([rng.choice(inst) for _ in inst]) for _ in range(reps))
        lo, hi = boots[int(0.025 * reps)], boots[int(0.975 * reps) - 1]
        lines.append(f"  {c[0]}-{round(100 * c[1])}: {diff(inst):+6.1f} [{lo:+6.1f}, {hi:+6.1f}]"
                     + ("  *" if lo > 0 or hi < 0 else ""))
    return lines


def excess_ci(s, n, reps=2000, seed=0):
    """Median excess over the best plan at team size n with a bootstrap 95 % interval over instances."""
    rng = random.Random(seed)
    lines = [f"N={n} median excess over the best plan (%) with bootstrap 95 % CI over solved instances"]
    out = {}
    for p in s.planners:
        xs = s.excess(p, s.select(n=n))
        boots = sorted(median([rng.choice(xs) for _ in xs]) for _ in range(reps))
        out[p] = (median(xs), boots[int(0.025 * reps)], boots[int(0.975 * reps) - 1])
        lines.append(f"  {LABEL[p]:<12} {out[p][0]:.2f} [{out[p][1]:.2f}, {out[p][2]:.2f}] ({len(xs)} solved)")
    return lines, out


def h4_block(s, reps=2000, seed=0):
    """H4 slopes with a bootstrap that resamples (cell, seed) maps, since instances are nested across N."""
    rng = random.Random(seed)
    lines = ["H4 (seed-level bootstrap; resamples the (cell, seed) maps, not runs)"]
    for p in ("cbs", "pp-rr"):
        by_unit = defaultdict(list)
        for i in s.instances:
            r = s.get(p, i)
            if r["success"] and s.n0[i] > 0 and r.get("resolved", 0) > 0:
                by_unit[(i[0], i[1], i[3])].append((s.n0[i], r["resolved"]))
        units = sorted(by_unit)
        if len(units) < 3:
            continue

        def fit(ps):
            xs, ys = [math.log(x) for x, _ in ps], [math.log(y) for _, y in ps]
            mx, my = statistics.fmean(xs), statistics.fmean(ys)
            sxx = sum((x - mx) ** 2 for x in xs)
            return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx if sxx else float("nan")
        b = fit([q for u in units for q in by_unit[u]])
        boots = sorted(fit([q for _ in units for q in by_unit[rng.choice(units)]]) for _ in range(reps))
        lines.append(f"H4b {LABEL[p]}: slope {b:.2f} [{boots[int(0.025 * reps)]:.2f}, {boots[int(0.975 * reps) - 1]:.2f}]"
                     f" ({sum(map(len, by_unit.values()))} runs in {len(units)} maps)")
    return lines


def mechanism(s):
    """Merges, failed merges and restarts recorded by CP-CBS (medians over solved runs, pooled)."""
    lines = ["CP-CBS mechanism from the records: median merges / failed merges / restarts over solved runs; "
             "share of solved runs with >=1 failed merge, >=1 restart"]
    for p in [q for q in s.planners if q.startswith("cpcbs")]:
        for n in s.ns:
            rs = s.solved(p, s.select(n=n))
            if rs:
                lines.append(f"  {LABEL[p]:<12} N={n:<4} {median([r['merges'] for r in rs]):6.1f} "
                             f"{median([r['failed_merges'] for r in rs]):4.1f} {median([r['restarts'] for r in rs]):4.1f}   "
                             f"{100 * sum(r['failed_merges'] > 0 for r in rs) / len(rs):4.0f}% "
                             f"{100 * sum(r['restarts'] > 0 for r in rs) / len(rs):4.0f}%  ({len(rs)} runs)")
    return lines


def cell_table(s, n, path, planners=("pp-rr", "cbs", "ecbs", "cpcbs8")):
    planners = [p for p in planners if p in s.planners]
    short = {"pp-rr": "PP-RR", "cbs": "CBS", "ecbs": "ECBS", "cpcbs4": r"$\kappa{=}4$", "cpcbs8": r"CP-CBS $\kappa{=}8$",
             "cpcbs16": r"$\kappa{=}16$"}
    out = [r"\begin{tabular}{@{}l" + "rr" * len(planners) + r"@{}}", r"\toprule",
           " & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{short[p]}}}" for p in planners) + r" \\",
           " & ".join(["Cell"] + [r"\%", "exc."] * len(planners)) + r" \\", r"\midrule"]
    for c in s.cells:
        inst = s.select(n=n, cell=c)
        out.append(f"{c[0]}-{round(100 * c[1])} & " + " & ".join(
            f"{100 * s.success(p, inst):.0f} & {fmt(median(s.excess(p, inst)), 2)}" for p in planners) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    Path(path).write_text("\n".join(out) + "\n")


def h2_checks(s):
    """The three parts of H2 checked separately: rise with N, rise with density, warehouse highest."""
    v = {c: [median([r["soc_ratio"] for r in s.solved("pp-rr", s.select(n=n, cell=c))]) for n in s.ns] for c in s.cells}
    rise = [c for c in s.cells if all(a <= b for a, b in zip(v[c], v[c][1:]))]
    strict = [c for c in s.cells if v[c][-1] > v[c][0]]
    lines = [f"H2a PP-RR median SOC/LB0 non-decreasing in N: {len(rise)}/{len(s.cells)} cells; "
             f"larger at N={max(s.ns)} than at N={min(s.ns)}: {len(strict)}/{len(s.cells)}"]
    fams = sorted({c[0] for c in s.cells})
    dens = sorted({c[1] for c in s.cells})
    inc = []
    for f in fams:
        col = [v[(f, d)][-1] for d in dens if (f, d) in v]
        inc.append(f"{f}: " + " ".join(f"{x:.3f}" for x in col) + (" increasing" if all(a < b for a, b in zip(col, col[1:])) else " not increasing"))
    lines.append(f"H2b at N={max(s.ns)}, by density per family: " + "; ".join(inc))
    top = max(s.cells, key=lambda c: v[c][-1])
    fam_mean = {f: statistics.fmean(v[(f, d)][-1] for d in dens if (f, d) in v) for f in fams}
    lines.append(f"H2c at N={max(s.ns)}: highest cell {top[0]}-{round(100 * top[1])} ({v[top][-1]:.3f}); family means "
                 + ", ".join(f"{f} {m:.4f}" for f, m in fam_mean.items()) + f"; highest family {max(fam_mean, key=fam_mean.get)}")
    return lines


def headline(s, n):
    """Derived ratios quoted in the text, computed here so that no number is typed by hand."""
    need = {"pp-rr", "ecbs", "cpcbs8", "cpcbs16"}
    if not need <= set(s.planners):
        return []
    inst = s.select(n=n)
    t = {p: median([s.time(p, i) for i in inst]) for p in s.planners}
    e = {p: median(s.excess(p, inst)) for p in s.planners}
    lines = [f"Headline ratios at N={n} (pooled medians)",
             f"  runtime CP-CBS k=8 / ECBS = {t['cpcbs8'] / t['ecbs']:.3f} ({100 * (1 - t['cpcbs8'] / t['ecbs']):.0f} % faster)",
             f"  runtime CP-CBS k=16 / ECBS = {t['cpcbs16'] / t['ecbs']:.3f}; k=8 / k=16 = {t['cpcbs8'] / t['cpcbs16']:.3f}"
             f" ({100 * (t['cpcbs8'] / t['cpcbs16'] - 1):+.0f} %)",
             f"  excess PP-RR / CP-CBS k=8 = {e['pp-rr'] / e['cpcbs8']:.1f}x; PP-RR / k=16 = {e['pp-rr'] / e['cpcbs16']:.1f}x"]
    for family in sorted({c[0] for c in s.cells}):
        fi = s.select(n=n, family=family)
        t8, t16 = (median([s.time(p, i) for i in fi]) for p in ("cpcbs8", "cpcbs16"))
        lines.append(f"  {family}: runtime k=8 / k=16 = {t8 / t16:.3f} ({100 * (t8 / t16 - 1):+.0f} %)")
    rr = [median(s.excess("pp-rr", s.select(n=n, cell=c))) for c in s.cells]
    ratios = [median(s.excess("pp-rr", s.select(n=n, cell=c))) / median(s.excess("cpcbs8", s.select(n=n, cell=c)))
              for c in s.cells if median(s.excess("cpcbs8", s.select(n=n, cell=c))) > 0]
    lines.append(f"  PP-RR per-cell median excess range {min(rr):.2f}-{max(rr):.2f} %; ratio to CP-CBS k=8 where k=8 > 0: "
                 f"{min(ratios):.1f}-{max(ratios):.1f}x ({len(ratios)} cells; k=8 has 0.00 in the others)")
    full = [c for c in s.cells if s.success("cpcbs8", s.select(n=n, cell=c)) == 1
            and s.success("ecbs", s.select(n=n, cell=c)) < 1]
    lines.append("  cells where k=8 solves 100 % and ECBS does not: " + ", ".join(
        f"{c[0]}-{round(100 * c[1])} (ECBS {100 * s.success('ecbs', s.select(n=n, cell=c)):.0f} %)" for c in full))
    return lines


def cert_table(s, n, path):
    """LaTeX table of the CP-CBS certificates at team size n."""
    out = [r"\begin{tabular}{@{}lrrrrrr@{}}", r"\toprule",
           r" & \multicolumn{3}{c}{All solved} & \multicolumn{3}{c}{CBS failed} \\",
           r"$\kappa_{\max}$ & median & max & optimal & inst. & median & optimal \\", r"\midrule"]
    inst = s.select(n=n)
    for p in [q for q in s.planners if q.startswith("cpcbs")]:
        gaps = [gap(r) for r in s.solved(p, inst) if "lb" in r]
        hard = [gap(s.get(p, i)) for i in inst if not s.get("cbs", i)["success"] and "lb" in s.get(p, i)]
        out.append(rf"{p[len('cpcbs'):]} & {median(gaps):.2f}\,\% & {max(gaps):.2f}\,\% & {100 * sum(g < 1e-9 for g in gaps) / len(gaps):.0f}\,\% & "
                   rf"{len(hard)} & {fmt(median(hard), 2)}\,\% & {sum(g < 1e-9 for g in hard)} \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    Path(path).write_text("\n".join(out) + "\n")


def latex_table(s, n, path):
    inst, every = s.select(n=n), s.instances
    out = [r"\begin{tabular}{@{}lrrrrr@{}}", r"\toprule",
           rf"Planner & Solved & Solved & Time (s) & Excess (\%) & Gap (\%) \\",
           rf" & all $N$ & $N{{=}}{n}$ & $N{{=}}{n}$ & $N{{=}}{n}$ & $N{{=}}{n}$ \\", r"\midrule"]
    for p in s.planners:
        gaps = [gap(r) for r in s.solved(p, inst) if "lb" in r]
        out.append(rf"{TEX[p]} & {100 * s.success(p, every):.0f}\,\% & {100 * s.success(p, inst):.0f}\,\% & "
                   rf"{median([s.time(p, i) for i in inst]):.1f} & {fmt(median(s.excess(p, inst)), 2)} & "
                   rf"{fmt(median(gaps), 2)} \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    Path(path).write_text("\n".join(out) + "\n")


def figure(s, path):
    """Success rate, runtime and excess cost against team size (pooled over cells)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "Liberation Sans", "DejaVu Sans"],
                         "pdf.fonttype": 42, "font.size": 8, "axes.labelsize": 8, "legend.fontsize": 7,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.linewidth": 0.6, "lines.linewidth": 1.2,
                         "lines.markersize": 3.5, "axes.spines.top": False, "axes.spines.right": False})
    style = {"pp-fixed": ("#E69F00", "o"), "pp-rr": ("#D55E00", "o"), "cbs": ("#000000", "s"), "ecbs": ("#56B4E9", "D"),
             "cpcbs4": ("#CC79A7", "^"), "cpcbs8": ("#0072B2", "^"), "cpcbs16": ("#009E73", "^"),
             "cpcbs1": ("#999999", "v"), "cpcbs2": ("#F0E442", "v"), "cpcbs32": ("#882255", "v"),
             "cpcbs-n": ("#332288", "x")}
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.25), constrained_layout=True)
    for k, p in enumerate(s.planners):
        color, marker = style[p]
        x = [n * 2 ** ((k - 3) * 0.035) for n in s.ns]          # small horizontal dodge
        kw = dict(color=color, marker=marker, label=LABEL[p].replace("k=", "κ="), capsize=1.5, elinewidth=0.7)
        inst = [s.select(n=n) for n in s.ns]
        rate = [s.success(p, i) for i in inst]
        ci = [wilson(round(r * len(i)), len(i)) for r, i in zip(rate, inst)]
        axes[0].errorbar(x, [100 * r for r in rate], yerr=[[max(0.0, 100 * (r - lo)) for r, (lo, _) in zip(rate, ci)],
                                                          [max(0.0, 100 * (hi - r)) for r, (_, hi) in zip(rate, ci)]], **kw)
        for ax, values in ((axes[1], [[s.time(p, j) for j in i] for i in inst]),
                           (axes[2], [s.excess(p, i) for i in inst])):
            med, q = [median(v) for v in values], [quartiles(v) if v else [math.nan] * 2 for v in values]
            ax.errorbar(x, med, yerr=[[max(0.0, m - a) for m, (a, _) in zip(med, q)],
                                      [max(0.0, b - m) for m, (_, b) in zip(med, q)]], **kw)
    for ax, label in zip(axes, ("Instances solved (%)", "Runtime (s)", "Cost above best plan (%)")):
        ax.set_xscale("log", base=2)
        ax.set_xticks(s.ns, [str(n) for n in s.ns])
        ax.set_xlabel("Drones N")
        ax.set_ylabel(label)
        ax.grid(True, linewidth=0.4, alpha=0.35)
    axes[1].set_yscale("log")
    for ax, tag in zip(axes, "abc"):
        ax.text(-0.22, 1.02, f"({tag})", transform=ax.transAxes, fontweight="bold", fontsize=8)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=len(s.planners),
               bbox_to_anchor=(0.5, -0.12), frameon=False)
    fig.savefig(path, bbox_inches="tight")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", type=Path)
    ap.add_argument("--figure", type=Path, help="write the main figure (PDF or SVG)")
    ap.add_argument("--latex", type=Path, help="write the LaTeX results table")
    ap.add_argument("--out", type=Path, help="also write the printed tables to this file")
    ap.add_argument("--cell-latex", type=Path, help="write the LaTeX per-cell table at the largest N")
    ap.add_argument("--cert-latex", type=Path, help="write the LaTeX certificate table at the largest N")
    args = ap.parse_args()
    path = args.runs or next((p for p in CANDIDATES if p.exists()), None)
    if path is None:
        sys.exit("no run records found; run `python -m cfmp.bench experiment.json` first")
    s = Study(load(path))
    n_top = max(s.ns)
    text = [f"{path.name}: {len(s.run)} runs, {len(s.instances)} instances, {len(s.cells)} cells, planners {s.planners}", ""]
    text += by_size(s) + [""] + by_family(s, n_top) + [""] + certificates(s) + [""] + hypotheses(s)
    # additions of the 2026-12-10 work package (Tasks A, E-records and F); the block above is unchanged
    text += ["", "=" * 20 + " additions (work package 2026-12-10) " + "=" * 20, ""]
    text += wilson_table(s) + [""] + by_cell(s, n_top) + [""]
    if "cpcbs8" in s.planners:
        text += dominance_detail(s) + [""] + paired_bootstrap(s) + [""]
        if "ecbs" in s.planners:
            text += cell_bootstrap(s, n_top) + [""]
    text += excess_ci(s, n_top)[0] + [""] + h4_block(s) + [""] + mechanism(s) + [""] + h2_checks(s) + [""] + headline(s, n_top)
    print("\n".join(text))
    if args.out:
        args.out.write_text("\n".join(text) + "\n")
    if args.latex:
        latex_table(s, n_top, args.latex)
    if args.figure:
        figure(s, args.figure)
    if args.cell_latex:
        cell_table(s, n_top, args.cell_latex)
    if args.cert_latex:
        cert_table(s, n_top, args.cert_latex)


if __name__ == "__main__":
    main()
