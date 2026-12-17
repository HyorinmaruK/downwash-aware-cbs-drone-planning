"""Physics-simulator flight check (analysis only; no hardware, no MAVLink).

Simulator: gym-pybullet-drones commit a997b05 (github.com/utiasDSL/gym-pybullet-drones), pybullet 3.2.7.
CP-CBS (k=8) plans are time-parameterized with the stop-and-go trapezoid of dynamics_check.py, scaled
to Crazyflie size by a factor S, and flown in gym-pybullet-drones (CF2X model, DSLPIDControl, PyBullet
physics at 240 Hz, control at 48 Hz), with the simulator's downwash model on (Physics.PYB_DW) or off
(Physics.PYB). Scaling: voxel h = 0.5 S m, r = 0.2 S m, r_z = 0.6 S m (S = 0.4: h = 0.2 m, r = 0.08 m,
r_z = 0.24 m; CF2X arm 0.0397 m + prop radius 0.0231 m = 0.063 m tip radius < r). Obstacles are not
added to the physics; clearance is measured geometrically against the scaled voxel map. Each plan step
lasts Ts = h / v for a nominal speed v (mean speed while moving). Measured on the flown trajectories at
48 Hz: min ||E^-1 (p_i - p_j)|| (planner requirement >= 2, exact between samples), min center distance,
inter-drone contacts reported by PyBullet, min obstacle clearance (requirement r), max tracking error,
crashes (z below 0.05 m above the floor). Usage:
  python ext/flight_pybullet.py --cells random:0.2 --n 16 --seeds 2 --speeds 0.4 0.8 --out file.jsonl
"""
import argparse, json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pybullet as p
from gym_pybullet_drones.envs.CtrlAviary import CtrlAviary
from gym_pybullet_drones.utils.enums import DroneModel, Physics
from gym_pybullet_drones.control.DSLPIDControl import DSLPIDControl
import dynamics_check as dc
from cfmp import bench, world
from cfmp.geometry import DT, H, R, RZ
from cfmp.planners import Problem
from cfmp.search import Grid, Timeout

CTRL, PYB, Z0, SETTLE = 48, 240, 0.3, 2.0


class CappedDW(CtrlAviary):
    """Variant of the stock downwash model (labelled 'cap'): the stock force
    alpha = c1 (r_prop / (4 dz))^2 exp(-dxy^2 / (2 beta^2)) grows without bound as dz -> 0 (above the
    source drone's own thrust for dz < 0.53 m directly below). Here alpha is capped at the source drone's
    weight m g, a momentum bound (the wake cannot push harder than the thrust that produces it, ~m g in
    hover). Everything else is the stock model."""

    def _downwash(self, nth_drone):
        for i in range(self.NUM_DRONES):
            dz = self.pos[i, 2] - self.pos[nth_drone, 2]
            dxy = np.linalg.norm(self.pos[i, 0:2] - self.pos[nth_drone, 0:2])
            if dz > 0 and dxy < 10:
                alpha = min(self.DW_COEFF_1 * (self.PROP_RADIUS / (4 * dz)) ** 2, self.M * self.G)
                beta = self.DW_COEFF_2 * dz + self.DW_COEFF_3
                p.applyExternalForce(self.DRONE_IDS[nth_drone], 4,
                                     forceObj=[0, 0, -alpha * np.exp(-.5 * (dxy / beta) ** 2)],
                                     posObj=[0, 0, 0], flags=p.LINK_FRAME, physicsClientId=self.CLIENT)


def plan(fam, dens, n, seed):
    free = world.make_map(fam, dens, np.random.default_rng(seed))
    inst = world.sample_instance(free, 32, np.random.default_rng(10_000 + seed), 10)
    grid = Grid(inst.free)
    try:
        prob = Problem(grid, inst.starts[:n], inst.goals[:n], time.monotonic() + 120, 600)
        res = bench.solve("cpcbs8", prob, seed, {**bench.DEFAULTS, "time_limit_s": 120})
    except Timeout:
        return None, inst
    return (None if res.paths is None else [[grid.xyz(v) for v in q] for q in res.paths]), inst


def fly(paths, S, speed, dw, rz=RZ, profile="trapezoid"):
    dc.SIM_DT = 1.0 / CTRL
    stretch = (H * S / speed) / DT                       # Ts = h / v
    reference = dc.reference_refined if profile == "refined" else dc.reference_trapezoid
    P, V, _ = reference(paths, stretch)                  # unscaled (voxel units * H)
    P, V = P * S, V * S
    P[:, :, 2] += Z0
    n = P.shape[1]
    settle = int(SETTLE * CTRL)
    P = np.concatenate([np.repeat(P[:1], settle, 0), P, np.repeat(P[-1:], settle, 0)])
    V = np.concatenate([np.zeros_like(V[:settle]), V, np.zeros_like(V[:settle])])
    cls = CappedDW if dw == "cap" else CtrlAviary
    env = cls(drone_model=DroneModel.CF2X, num_drones=n, initial_xyzs=P[0],
              physics=Physics.PYB_DW if dw else Physics.PYB, pyb_freq=PYB, ctrl_freq=CTRL, gui=False)
    ctrl = [DSLPIDControl(drone_model=DroneModel.CF2X) for _ in range(n)]
    obs, _ = env.reset()
    Q, contacts, crashed = [], set(), set()
    action = np.zeros((n, 4))
    for t in range(len(P)):
        for i in range(n):
            action[i], _, _ = ctrl[i].computeControlFromState(control_timestep=1 / CTRL, state=obs[i],
                                                               target_pos=P[t, i], target_vel=V[t, i])
        obs, *_ = env.step(action)
        Q.append(obs[:, 0:3].copy())
        for c in p.getContactPoints(physicsClientId=env.CLIENT):
            a, b = c[1], c[2]
            if a in env.DRONE_IDS and b in env.DRONE_IDS and a != b:
                contacts.add(tuple(sorted((a, b))))
        crashed.update(np.flatnonzero(obs[:, 2] < 0.05).tolist())
    env.close()
    Q = np.array(Q)
    E = np.array([1 / (R * S), 1 / (R * S), 1 / (rz * S)])
    dc.E_INV = E
    sep, bad = dc.min_separation(Q[settle:])
    iu = np.triu_indices(n, 1)
    dmin = min(np.linalg.norm((q[:, None] - q[None])[iu], axis=1).min() for q in Q[settle:])
    return dict(stretch=round(stretch, 4), min_sep=round(float(sep), 3), pairs_viol=bad,
                min_center_dist=round(float(dmin), 4), contacts=len(contacts), crashed=len(crashed),
                max_track_err=round(float(np.linalg.norm(Q[settle:] - P[settle - 1:-1], axis=2).max()), 4),
                Q=Q[settle:], P=P)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", nargs="+", default=["random:0.2"])
    ap.add_argument("--n", type=int, nargs="+", default=[16])
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--speeds", type=float, nargs="+", default=[0.4, 0.8, 1.6])
    ap.add_argument("--scale", type=float, default=0.4)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dw", nargs="+", default=["off", "on"], choices=["off", "on", "cap"],
                    help="off: Physics.PYB; on: stock Physics.PYB_DW; cap: PYB_DW with the momentum cap")
    ap.add_argument("--profile", default="trapezoid", choices=["trapezoid", "refined"],
                    help="trapezoid: stop at every waypoint (dynamics_check.reference_trapezoid); refined: the "
                    "certified C2 trajectories of cfmp/trajectory.py")
    ap.add_argument("--rz", type=float, help="plan (and test separation) with this vertical radius, unscaled "
                    "(conflict tables rebuilt by ext/rz_bench.py); default r_z = 0.6 m")
    a = ap.parse_args()
    S = a.scale
    rz = RZ
    if a.rz is not None:
        from ext import rz_bench
        rz_bench.install(a.rz); rz = a.rz
    with open(a.out, "a") as out:
        for cell in a.cells:
            fam, dens = cell.split(":"); dens = float(dens)
            for n in a.n:
                for seed in range(a.seeds):
                    paths, inst = plan(fam, dens, n, seed)
                    if paths is None:
                        print(f"FAILED plan {cell} N={n} seed={seed}", flush=True); continue
                    for v in a.speeds:
                        for dw in [{"off": False, "on": True, "cap": "cap"}[d] for d in a.dw]:
                            t0 = time.time()
                            r = fly(paths, S, v, dw, rz, a.profile)
                            Qp = r.pop("Q").copy(); r.pop("P"); Qp[:, :, 2] -= Z0
                            # clearance in the plan frame, unscaled back to voxel metres for the voxel test
                            r["min_clear"] = round(float(dc.min_clearance(Qp / S, inst.free)) * S, 4)
                            row = {"cell": cell, "n": n, "seed": seed, "speed": v, "downwash": dw, "scale": S,
                                   "profile": a.profile,
                                   "r": R * S, "rz": rz * S, "rz_plan": rz, **r, "wall_s": round(time.time() - t0, 1)}
                            out.write(json.dumps(row) + "\n"); out.flush()
                            print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
