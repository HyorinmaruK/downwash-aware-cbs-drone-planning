# cfmp: conflict-free 3D motion planning for multi-drone teams

Code, run records and paper for *Conflict-Free 3D Motion Planning for Multi-Drone Teams: A
Downwash-Aware Hybrid of CBS and Prioritized Planning* ([paper on alphaXiv](https://www.alphaxiv.org/abs/2612.downwash-aware-cbs-drone-planning)). Python 3.11+ with NumPy (matplotlib
only for the figures). A 6-connected voxel grid, drones modeled as vertically elongated
ellipsoids (downwash), planners that share one space-time A*, one exact conflict test and one
verifier, and a trajectory layer that turns plans into certified C2 trajectories.

```sh
python main_results.py                        # main study: the paper's tables and hypothesis checks
python analysis_ext.py all                    # every extension study (EECBS, validation, r_z, MovingAI,
                                              # trajectory layer, H4 decomposition, tracking)
python ext/flight_analysis.py                 # PyBullet flights, both trajectory profiles
python analysis.py                            # kappa sweep and instrumented rerun, figures
python -m unittest discover -s tests          # unit tests
```

All scripts read the released run records in `data/` and use only the standard library and
NumPy for the numbers. Every number in the paper is printed by one of them. A run succeeds if
it returns a verified plan within the 60 s limit; in the runtime medians every failure counts
as 60 s; certified gaps are computed from the unrounded sum of costs and lower bound.

## Reproducing a study

`bash run.sh [config]` builds `.venv`, runs the unit tests and then the studies listed under
`"entries"` in the config (default `experiment.json`). Each study writes one JSON line per run
to `results/`, flushed after every run.

| Config | Study | Records in `data/` | Analysis |
|---|---|---|---|
| `experiment-full.json` | main study, 3150 runs | `runs.jsonl` | `main_results.py` |
| `experiment-sweep.json` | kappa sweep, 1200 runs | `sweep.jsonl` | `analysis.py` |
| `experiment-mech.json` | instrumented CP-CBS rerun, 1350 runs | `mech.jsonl` | `analysis.py` |
| `experiment.json` | EECBS study (1350 runs), EECBS bound validation (714 runs), point-mass tracking | `eecbs-full.jsonl`, `eecbs-validation.jsonl`, `dynamics.txt` | `analysis_ext.py eecbs`, `validation`, `dynamics` |
| `experiment-rz.json` | downwash radius r_z in {0.4, 0.6, 0.8} m, 4320 runs | `rz.jsonl` | `analysis_ext.py rz`, `h4` |
| `experiment-movingai.json` | MovingAI maps against the official EECBS, 740 runs | `movingai-runs.jsonl` | `analysis_ext.py movingai` |
| `experiment-flight.json` | gym-pybullet-drones flights, 288 flights | `flight/*.jsonl` | `ext/flight_analysis.py` |

The trajectory layer runs on every verified plan of the EECBS, r_z and MovingAI studies
(`"trajectory": true`); `analysis_ext.py trajectory` summarizes it.

* The MovingAI study (`ext/movingai.py`) compiles the official EECBS of Li, Ruml and Koenig
  (github.com/Jiaoyang-Li/EECBS, commit 06ec705, USC research license; fetched, not included)
  with `ext/build_eecbs.sh`, which needs git, a C++14 compiler and Boost
  (`brew install boost` on macOS). The maps and scenarios in `data/movingai/` are from the
  MovingAI MAPF benchmark (movingai.com/benchmarks/mapf), see `data/movingai/README.md`.
* The flight study needs its own environment, because gym-pybullet-drones needs NumPy 2.5:
  `run.sh` builds `.venv-flight` from `requirements-flight.txt` (on recent macOS SDKs pybullet
  3.2.7 builds only with `CFLAGS="-Dfdopen=fdopen"`, which `run.sh` sets).

## Files

| File | Contents |
|---|---|
| `cfmp/geometry.py` | Collision checking: ellipsoid separation and the exact per-step test (Eqs. 1-2), as lookup tables |
| `cfmp/world.py` | Maps (random, urban, warehouse), largest free component, BFS distances, start-goal sampling |
| `cfmp/search.py` | Space-time A* (the course's A*, run over (voxel, time) states) and the focal search of ECBS |
| `cfmp/planners.py` | PP-fixed, PP-RR, CBS, ECBS, EECBS, CP-CBS (Algorithm 1) and its lower bound (Proposition 2) |
| `cfmp/trajectory.py` | Trajectory layer: quintic time scalings, certified separation, stop insertion (Proposition 3) |
| `cfmp/verify.py` | Independent plan checker |
| `cfmp/bench.py` | Benchmark driver; cells run in parallel worker processes |
| `ext/rz_bench.py` | The benchmark with another vertical (or horizontal) radius |
| `ext/validate_eecbs.py` | EECBS bounds against the CBS optimum |
| `ext/movingai.py`, `ext/build_eecbs.sh` | MovingAI maps in the point model, against the official EECBS |
| `dynamics_check.py`, `ext/dynamics_study.py` | Point-mass tracking of plans (linear, trapezoid, refined references) |
| `ext/flight_pybullet.py`, `ext/flight_study.py` | Flights in gym-pybullet-drones |
| `main_results.py`, `analysis.py`, `analysis_ext.py`, `ext/flight_analysis.py` | Every number, table and figure of the paper |
| `paper.tex`, `references.bib`, `figs/`, `paper.pdf` | The paper |
| `DRONE_FEASIBILITY.md`, `feasibility/` | Hardware feasibility analysis; `plan_to_sitl_waypoints.py` is SIM ONLY |

Planner names in the configs: `pp-fixed`, `pp-rr`, `cbs`, `ecbs` (weight `ecbs_w`),
`eecbs-full` (weight `eecbs_w`), `cpcbs<k>` (kappa_max = k, budget B), `cpcbs-n` (kappa_max = N,
no budget).
