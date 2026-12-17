"""SIM ONLY -- convert a CP-CBS plan into ArduPilot-style mission files for ArduPilot SITL.

    python -m feasibility.plan_to_sitl_waypoints --out feasibility/sitl_only_example

!!! SIM ONLY. This script writes text files and nothing else. It opens no serial port or socket, sends
!!! no MAVLink, and must not be used to fly real hardware: the plans assume drones of radius 0.2 m,
!!! perfect position tracking and exact timing (see DRONE_FEASIBILITY.md).

What it writes, per drone k:
  drone_k.waypoints   QGC WPL 110 mission (home, takeoff, DO_CHANGE_SPEED, one NAV_WAYPOINT per change of
                      direction with the plan's waits as hold times, NAV_LAND). An AUTO mission does NOT keep
                      the plan's timing across vehicles, so it is only for visual inspection in SITL.
  drone_k.setpoints.csv  time-indexed local ENU positions (t, x, y, z) at every plan step: what a future
                      GUIDED-mode SITL driver would have to stream to reproduce the timing the plan's
                      separation guarantee depends on.
The voxel grid is mapped to metres with --voxel (default 0.5 m; use >= 0.8 m for a 7-inch quad with the
paper's margin, see feasibility/envelope.py) and offset to --lat/--lon (default: ArduPilot SITL's CMAC field).
"""
import argparse
import math
import random
import time
from pathlib import Path

import numpy as np

from cfmp import world
from cfmp.geometry import DT
from cfmp.planners import Problem, cp_cbs
from cfmp.search import Grid
from cfmp.verify import verify

EARTH = 6378137.0
CMAC = (-35.363261, 149.165230)            # SITL's default "CMAC" location (Canberra Model Aircraft Club)


def to_latlon(x, y, lat0, lon0):
    return lat0 + math.degrees(y / EARTH), lon0 + math.degrees(x / (EARTH * math.cos(math.radians(lat0))))


def compress(path):
    """Keep the cells where the direction changes or a wait starts/ends; return (cell, hold steps) pairs."""
    out = [[path[0], 0]]
    for k in range(1, len(path)):
        if path[k] == path[k - 1]:
            out[-1][1] += 1                       # wait in place -> hold time at the last waypoint
            continue
        if len(out) >= 2 and out[-1][1] == 0:
            d1 = np.subtract(out[-1][0], out[-2][0])
            d2 = np.subtract(path[k], out[-1][0])
            if (np.sign(d1) == np.sign(d2)).all():
                out[-1][0] = path[k]              # same direction, extend the segment
                continue
        out.append([path[k], 0])
    return out


def write_mission(path_xyz, file, voxel, alt0, lat0, lon0, origin):
    rows = ["QGC WPL 110"]
    lat, lon = to_latlon(*(np.subtract(path_xyz[0][:2], origin[:2]) * voxel), lat0, lon0)
    rows.append(f"0\t1\t0\t16\t0\t0\t0\t0\t{lat:.8f}\t{lon:.8f}\t0.000000\t1")             # home (overwritten by ArduPilot)
    z0 = alt0 + path_xyz[0][2] * voxel
    rows.append(f"1\t0\t3\t22\t0\t0\t0\t0\t0\t0\t{z0:.3f}\t1")                              # NAV_TAKEOFF
    rows.append(f"2\t0\t2\t178\t1\t{voxel / DT:.3f}\t-1\t0\t0\t0\t0\t1")                    # DO_CHANGE_SPEED (ground speed)
    seq = 3
    for cell, hold in compress(path_xyz):
        lat, lon = to_latlon(*(np.subtract(cell[:2], origin[:2]) * voxel), lat0, lon0)
        rows.append(f"{seq}\t0\t3\t16\t{hold * DT:.2f}\t0\t0\t0\t{lat:.8f}\t{lon:.8f}\t{alt0 + cell[2] * voxel:.3f}\t1")
        seq += 1
    rows.append(f"{seq}\t0\t3\t20\t0\t0\t0\t0\t0\t0\t0\t1")              # NAV_LAND
    Path(file).write_text("\n".join(rows) + "\n")


def main():
    ap = argparse.ArgumentParser(description="SIM ONLY: CP-CBS plan -> ArduPilot SITL mission files")
    ap.add_argument("--out", type=Path, default=Path("feasibility/sitl_only_example"))
    ap.add_argument("--family", default="warehouse")
    ap.add_argument("--density", type=float, default=0.2)
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--voxel", type=float, default=0.5)
    ap.add_argument("--alt0", type=float, default=2.0, help="altitude (m above home) of grid layer z=0")
    ap.add_argument("--lat", type=float, default=CMAC[0])
    ap.add_argument("--lon", type=float, default=CMAC[1])
    a = ap.parse_args()
    free = world.make_map(a.family, a.density, np.random.default_rng(a.seed))
    inst = world.sample_instance(free, a.n, np.random.default_rng(10_000 + a.seed), 10)
    grid = Grid(inst.free)
    prob = Problem(grid, inst.starts, inst.goals, time.monotonic() + 60)
    res = cp_cbs(prob, 8, 1000, random.Random(a.seed))
    xyz = [[grid.xyz(v) for v in p] for p in res.paths]
    assert verify(inst.free, inst.starts, inst.goals, xyz) == [], "plan rejected by the verifier"
    a.out.mkdir(parents=True, exist_ok=True)
    origin = np.min([p[0] for p in xyz], axis=0)
    for k, p in enumerate(xyz):
        write_mission(p, a.out / f"drone_{k}.waypoints", a.voxel, a.alt0, a.lat, a.lon, origin)
        T = len(p)
        with open(a.out / f"drone_{k}.setpoints.csv", "w") as f:
            f.write("# SIM ONLY - time-indexed local ENU setpoints (m) relative to the plan origin\nt_s,x_m,y_m,z_m\n")
            for t, c in enumerate(p):
                x, y, z = (np.subtract(c, origin) * a.voxel).tolist()
                f.write(f"{t * DT:.2f},{x:.3f},{y:.3f},{a.alt0 + c[2] * a.voxel:.3f}\n")
    (a.out / "README.txt").write_text(
        "SIM ONLY. Generated by feasibility/plan_to_sitl_waypoints.py for ArduPilot SITL inspection.\n"
        f"{a.family}-{round(100 * a.density)}, N={a.n}, seed={a.seed}, voxel={a.voxel} m, CP-CBS k=8; "
        f"plan verified; SOC={sum(len(p) - 1 for p in xyz)} steps.\n"
        "Do NOT upload these files to a real vehicle. AUTO missions do not preserve the inter-drone timing.\n")
    print(f"SIM ONLY: wrote {len(xyz)} missions and setpoint files to {a.out}")


if __name__ == "__main__":
    main()
