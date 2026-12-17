"""Summary of the gym-pybullet-drones flights (data/flight/*.jsonl, written by ext/flight_study.py).
Every number is computed here.
Usage: python ext/flight_analysis.py [--flights 'data/flight/*.jsonl'] [--latex figs/tab-flight.tex]"""
import argparse
import glob
import json
import math
import statistics

ap = argparse.ArgumentParser()
ap.add_argument("--flights", default="data/flight/*.jsonl")
ap.add_argument("--latex")
a = ap.parse_args()
rows = [json.loads(line) for f in sorted(glob.glob(a.flights)) for line in open(f)]
if not rows:
    raise SystemExit(f"no flight records match {a.flights}")
for r in rows:
    r.setdefault("profile", "trapezoid")
profiles = [p for p in ("trapezoid", "refined") if any(r["profile"] == p for r in rows)]
plans = {(r["cell"], r["n"], r["seed"]) for r in rows}
print(f"{len(rows)} flights, {len(plans)} plans, cells {sorted({r['cell'] for r in rows})}, N {sorted({r['n'] for r in rows})}, "
      f"profiles {profiles}")
safe = lambda r: r["pairs_viol"] == 0 and r["contacts"] == 0 and r["crashed"] == 0
DW = {False: "off", True: "on", "cap": "cap"}
out = []
for prof in profiles:
    rp = [r for r in rows if r["profile"] == prof]
    print(f"\n{prof}: {len(rp)} flights; drone-drone contacts in {sum(r['contacts'] > 0 for r in rp)}; "
          f"closest centers {min(r['min_center_dist'] for r in rp):.3f} m; "
          f"obstacle clearance >= r in {sum(r['min_clear'] >= r['r'] - 1e-9 for r in rp)}")
    print("  speed  dw   flights  sep_ok  no_crash  drone_safe  min_sep  med_err  max_err  min_clear")
    for v in sorted({r["speed"] for r in rp}):
        for dw in (False, True, "cap"):
            rs = [r for r in rp if r["speed"] == v and r["downwash"] == dw]
            if not rs:
                continue
            k = len(rs)
            o = dict(prof=prof, v=v, dw=dw, k=k, safe=sum(map(safe, rs)), sep=min(r["min_sep"] for r in rs),
                     err=statistics.median(r["max_track_err"] for r in rs), clr=min(r["min_clear"] for r in rs))
            print(f"  {v:5.2f}  {DW[dw]:<4} {k:7d}  {sum(r['pairs_viol'] == 0 for r in rs):3d}/{k}  "
                  f"{sum(r['crashed'] == 0 for r in rs):5d}/{k}  {o['safe']:6d}/{k}  {o['sep']:7.3f}  {o['err']:7.3f}  "
                  f"{max(r['max_track_err'] for r in rs):7.3f}  {o['clr']:8.3f}")
            out.append(o)
# stock downwash force of the CF2X URDF (dw_coeff 2267.18, .16, -.11; prop radius 0.0231 m; m g = 0.265 N)
c1, c2, c3, rp, mg = 2267.18, 0.16, -0.11, 2.31348e-2, 0.027 * 9.8
force = lambda dz, dxy: c1 * (rp / (4 * dz)) ** 2 * math.exp(-0.5 * (dxy / (c2 * dz + c3)) ** 2)
print("\nstock downwash force / source weight at (dz, dxy) in m:",
      ", ".join(f"({dz}, {dxy}): {force(dz, dxy) / mg:.2f}" for dz, dxy in [(0.48, 0.0), (0.96, 0.0)]))
print(f"dz below which the stock force directly below exceeds m g: {rp / 4 * (c1 / mg) ** 0.5:.3f} m")
if a.latex:
    key = {(o["prof"], o["v"], DW[o["dw"]]): o for o in out}
    with open(a.latex, "w") as f:
        f.write("\\begin{tabular}{@{}rl" + "rrr" * len(profiles) + "@{}}\n\\toprule\n & & "
                + " & ".join(f"\\multicolumn{{3}}{{c}}{{{p.capitalize()}}}" for p in profiles) + " \\\\\n"
                + "".join(f"\\cmidrule(lr){{{3 + 3 * j}-{5 + 3 * j}}}" for j in range(len(profiles)))
                + "\n$v$ & DW" + " & Safe & Sep. & Err." * len(profiles) + " \\\\\n\\midrule\n")
        for v in sorted({o["v"] for o in out}):
            for dw in ("off", "on", "cap"):
                cells = [key.get((p, v, dw)) for p in profiles]
                if not any(cells):
                    continue
                f.write(f"{v:.1f} & {dw}" + "".join(f" & {c['safe']}/{c['k']} & {c['sep']:.3f} & {c['err']:.3f}"
                                                     if c else " & -- & -- & --" for c in cells) + " \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")
    print(f"wrote {a.latex}")
