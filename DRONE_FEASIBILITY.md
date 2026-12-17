# Putting CP-CBS on real drones: feasibility and a staged plan

*Analysis only, written 2026-12-10 (America/New_York). Nothing in this repository arms, flies, or
sends MAVLink to a vehicle. `feasibility/plan_to_sitl_waypoints.py` only writes text files, is
labelled SIM ONLY, and must not be uploaded to real hardware.*

Numbers marked **[env]** come from `python -m feasibility.envelope` (output saved in
`feasibility/envelope-output.txt`). The code uses the paper's frozen conflict model
(`cfmp/geometry.py`) unchanged and checks that its own parametric copy reproduces the frozen
tables exactly. Prices and specs are cited to the page they came from. Pages were read on
2026-12-10, and prices are US list prices before tax and shipping.

## 1. Bottom line

| Question | Answer |
|---|---|
| Can CP-CBS run on real hardware *today*? | **No.** The single drone has not hovered yet, two hardware gates are still open (the rear-left motor wire and a compass inconsistency), and there is only one airframe. |
| Is the planner the bottleneck? | No. Planning is offline. In the released runs every planner has a median runtime of 1.28 s or less up to N = 32 (`main_results.py`). The gaps are the **plan-to-trajectory step**, **localization**, **timing**, and the **number of airframes**. |
| Does the paper's drone model fit the 7-inch quad? | **Only with no margin left.** The tip radius is 0.2364 m [env], larger than the model's r = 0.2 m, which includes a 0.08 m margin. Because the grid is discrete, the conflict tables happen to stay identical up to r = 0.2372 m (with rz = 3r). That leaves a real margin of **0.0008 m** instead of 0.08 m [env]. Adding the paper's 0.08 m margin breaks both grid assumptions (r < h/2 and 2r < h) [env]. |
| Cleanest fix | Scale the grid rather than the model. With h = 0.5 · r/0.2, a voxel of **0.791 m** keeps every table and proof valid for the 7-inch quad plus the 0.08 m margin. The plan then flies at 1.58 m/s with Δt = 0.5 s [env]. |
| Outdoor GPS only? | **Not at plan resolution.** The M8N GPS is rated at 2.5 m CEP (autonomous). Its 95 % radius of 4.41 m makes the effective drone radius 4.73 m, which would need about 11.8 m voxels [env]. RTK (F9P class, 0.01 m + 1 ppm CEP) brings that to about 0.84 m [env]. |
| Indoors? | Needs external positioning: motion capture, Lighthouse, or visual-inertial odometry. ArduPilot supports this through its non-GPS navigation options. |
| Realistic path to "a swarm flies a CP-CBS plan" | SITL with N simulated copters, then 1 real drone plus N−1 virtual drones, then an indoor swarm of small drones (Crazyflie class). Several large drones outdoors comes last, with RTK and the required waivers. |

## 2. What the paper's plan is, and why it is not a flyable trajectory

A CP-CBS plan is a list of voxels per drone, one every Δt = 0.5 s, on a 0.5 m grid. Each step is
a straight move at a constant 1 m/s, with instant changes of direction and speed. The separation
guarantee (paper Eq. 2) is exact **only for that motion model**. A real multirotor:

* cannot turn 90° at 1 m/s instantly. ArduPilot's waypoint controller rounds corners and
  ramps speed with acceleration and jerk limits, so the real path leaves the voxel centre line
  exactly where the model assumes it doesn't;
* tracks a setpoint with some error, and each drone has its own error;
* does not share a clock with the other drones unless something enforces one.

**Timing is a safety parameter.** Being late by δ seconds displaces a drone along its path by v·δ.
At the paper's 1 m/s, a 0.1 s slip is 0.100 m, or 20 % of a voxel. At the scaled 1.58 m/s, a 0.25 s
slip is 0.396 m, or 50 % of a voxel [env]. A plain ArduPilot AUTO mission (one `.waypoints` file per
drone) **does not preserve inter-drone timing**, so it cannot carry the plan's guarantee. It is
only useful for looking at the paths. A time-indexed stream of position setpoints in GUIDED mode
(`SET_POSITION_TARGET_LOCAL_NED`, see ArduPilot's
[Copter commands in Guided mode](https://ardupilot.org/dev/docs/copter-commands-in-guided-mode.html))
from one clock is the minimum. The SIM-ONLY converter writes both formats so they can be compared
in SITL.

**What closes the gap** (the paper's Discussion lists this as future work):
1. Time-parameterised trajectory refinement with velocity, acceleration and jerk limits, in the
   spirit of Preiss et al. and Hönig et al. (both cited in the paper).
2. Inflate r and rz by the measured tracking error and timing error, then choose h from the
   inflated radius (section 3).
3. Re-verify the *refined* trajectories with the continuous-time check, not the voxel plan.

## 3. Safety envelope: 7-inch prop disc against r = 0.2 m and rz = 0.6 m

Geometry (sources: GEPRC Mark4 page, 7-inch = 295 mm motor-to-motor; HQProp 7-inch = 0.1778 m):
tip radius = 0.295/2 + 0.1778/2 = **0.2364 m** [env].

| Case | r (m) | rz (m) | r < h/2 | 2r < h | hovering offsets that conflict | conflicting (offset, action pair) entries | neighbourhood needed |
|---|---|---|---|---|---|---|---|
| paper model | 0.200 | 0.600 | yes | yes | 5 | 501 | (2,2,4) |
| 7-inch, no margin | 0.236 | 0.709 | yes | yes | 5 | 501 | (2,2,4) |
| 7-inch + 0.08 m margin | 0.316 | 0.949 | **no** | **no** | 27 | 2107 | **(3,3,5)** |
| 7-inch + margin, rz kept at 0.6 | 0.316 | 0.600 | **no** | **no** | 17 | 1313 | **(3,3,4)** |

All values are from [env]. rz = 3r follows the paper's modelling choice. Measuring the real
downwash extent is still open.

**What this means**

* *As-is (h = 0.5 m):* a 7-inch quad gives the same conflict tables as the paper's model, so every
  plan in the paper stays conflict-free for 7-inch drones flying exactly on the plan. The margin
  for everything else (tracking, timing, gusts, localization) is only **0.8 mm** with rz = 3r, or
  13.6 mm if rz stays at 0.6 m [env]. In practice that is no margin.
* *With the paper's 0.08 m margin on top:* I re-checked 18 plans that CP-CBS returned under the
  frozen model (κ = 8; random, urban and warehouse maps at 20 % density; N = 16 and 32; 3 seeds).
  Checked against the larger drone, they contain **251 conflicting pair-steps over 111 drone
  pairs**, and **8650 of 20345 steps** bring the body within r of an occupied voxel. With the bare
  7-inch radius the same plans have 0 and 0 [env]. The obstacle reduction "stay in free voxels"
  (paper Sec. III-B) needs r < h/2 and no longer holds.
* *Recommended:* change the voxel size, not the model. h = 0.791 m keeps the frozen tables, the
  verifier and Propositions 1–2 valid for r = 0.316 m and rz = 0.949 m. The paper's 30×30×10 m box
  becomes 37×37×12 voxels [env]. In other words, a 7-inch team needs about 0.8 m lanes, while the
  paper's results describe 0.5 m lanes for 0.2 m drones.

## 4. Localization

| Source | Spec | Effective r (7-inch + 0.08 m + 95 % error) | Voxel h |
|---|---|---|---|
| Holybro Pixhawk 4 GPS (u-blox NEO-M8N) | 2.5 m CEP autonomous, 2.0 m with SBAS ([u-blox NEO-M8 datasheet](https://content.u-blox.com/sites/default/files/NEO-M8_DataSheet_%28UBX-13003366%29.pdf); Holybro lists 2.5 m on its [M8N/M9N page](https://docs.holybro.com/gps-and-rtk-system/m8n-m9n-m10-gps/dronecan-m9n-m8n/overview)) | 4.73 m [env] | 11.83 m [env] |
| RTK, u-blox ZED-F9P class | 0.01 m + 1 ppm CEP ([ZED-F9P integration manual](https://content.u-blox.com/sites/default/files/ZED-F9P_IntegrationManual_UBX-18010802.pdf)) | 0.33 m [env] | 0.84 m [env] |
| Bitcraze Lighthouse (indoor, Crazyflie) | mean and median error about 2–4 cm against mocap ([Bitcraze, 2021-05-17](https://www.bitcraze.io/2021/05/lighthouse-positioning-accuracy/)) | n/a (small drones) | 0.5 m is fine |
| Motion capture / VIO with ArduPilot | supported as GPS substitutes ([non-GPS navigation](https://ardupilot.org/copter/docs/common-non-gps-navigation-landing-page.html), [OptiTrack](https://ardupilot.org/copter/docs/common-optitrack.html)) | depends on the system | measure first |

The 95 % radius uses a circular-Gaussian conversion from CEP (R95 ≈ 1.77·CEP). It is an
approximation, and real GPS error is also biased and correlated in time. Each drone's r is
inflated by its own error, so the 2r separation covers both drones' errors. Conclusion: **GPS-only
CP-CBS outdoors would mean voxels about 12 m wide**. That still works for spreading drones out
over a field, but not for the paper's dense 3D maps. RTK or indoor positioning is required for
plan-level separation. The paper's 0.5 m voxels are only reachable indoors with mocap or
Lighthouse-class positioning, or outdoors with RTK plus the 0.8 m voxels from section 3.

## 5. The path from simulation to drones

**Stage 0: desk work, no hardware (now).**
* Finish the paper (this work package).
* Add trajectory refinement plus a check of the refined trajectories (section 2).
* Choose h from r_eff = r_body + margin + tracking error + localization error (section 3–4).

**Stage 1: ArduPilot SITL with N copters, all simulated.** ArduPilot launches several vehicles
from one command ([Using SITL, "Swarming with SITL"](https://ardupilot.org/dev/docs/using-sitl-for-ardupilot-testing.html)):
`sim_vehicle.py -v Copter --count N --auto-sysid --location CMAC --swarm <file> --mcast`. The
SITL-only converter here writes per-drone `.waypoints` (to look at the paths) and time-indexed
`setpoints.csv` (what a future GUIDED-mode SITL driver would stream). Measure the tracking and
timing error of every simulated copter against the plan, and re-check separation on the *logged*
positions. Exit criterion: zero separation violations in SITL logs at the chosen h, for N up to
about 16.

**Stage 2: one real drone, CP-CBS not involved yet.** Close the open gates first: the rear-left
motor wire, the compass inconsistency, first hover, then position hold (Loiter) with logs. Measure
how far position hold drifts on GPS outdoors. Keep the lab Pixhawk 4 as a bench spare for
configuration and parameter checks with props off. Once the first airframe is proven, it can
become the flight controller of a second airframe.

**Stage 3: 1 real drone plus N−1 virtual drones.** The real drone flies its own CP-CBS trajectory
as a single time-indexed path, while SITL copters fly the others in the same frame. The ground
station (the Pi 4) compares real and virtual positions live. Inter-drone conflicts are virtual,
so a planning or tracking error costs a log entry, not a crash. The physical risk is the one
drone near obstacles or people, so fly in an open field inside a geofence, with obstacle-free
voxels at first. With GPS only, use the large-voxel version (section 4). With RTK, use about
0.84 m voxels. The Raspberry Pi 5 would host the setpoint streamer. The Hailo and the IMX708 are
not needed for CP-CBS, which plans on a known map, but they are the natural path to VIO and
perception later.

**Stage 4: indoor swarm of small drones.** Crazyflie-class drones fit the paper's model as it
stands. The frame is 92 × 92 mm motor-to-motor ([Bitcraze spec](https://www.bitcraze.io/products/crazyflie-2-1-plus/)),
far inside r = 0.2 m. With Lighthouse positioning, the 0.5 m grid of the paper can be flown
literally in a lab-sized box. That needs a much smaller world than 30×30×10 m, so N is limited
by room volume, not by the planner. Crazyswarm (Preiss et al.) is the established execution
stack. Flight time is 7 minutes on the stock battery (Bitcraze spec), so missions are short.

**Stage 5: several large drones outdoors (last).** This needs N airframes, RTK on each, a
measured downwash rz, and regulatory cover. In the US, 14 CFR §107.35 says one person may not act
as remote pilot of more than one unmanned aircraft at a time
([eCFR](https://www.ecfr.gov/current/title-14/chapter-I/subchapter-F/part-107/subpart-B/section-107.35)),
so a one-pilot swarm needs a waiver, or one pilot per drone. Boston airspace near Logan adds
airspace authorization. Check BU's own drone policy as well.

## 6. Rough costs (only where a page gave a price)

| Item | Price | Source |
|---|---|---|
| Crazyflie 2.1+ (one drone) | $240 | [Bitcraze store](https://store.bitcraze.io/products/crazyflie-2-1-plus) (the shop front showed it as temporarily out of stock) |
| Lighthouse positioning deck | $95 | [Bitcraze store, positioning](https://store.bitcraze.io/collections/positioning) (temporarily out of stock) |
| Lighthouse V2 base station | $240 | same page (temporarily out of stock) |
| Lighthouse swarm bundle, Crazyflie 2.1+ | $4,050 | same page (contents not checked) |
| Holybro H-RTK F9P Rover (rover, per drone) | $205 | [Holybro store](https://holybro.com/products/h-rtk-f9p-gnss-series) |
| Holybro H-RTK F9P Base | $259 | [Holybro store](https://holybro.com/products/h-rtk-f9p-base) |
| ArduPilot SITL | free, open source | [ArduPilot docs](https://ardupilot.org/dev/docs/using-sitl-for-ardupilot-testing.html) |

Examples (simple sums of the prices above, not quotes):
* RTK for the one existing drone: rover plus base = $464.
* A 4-drone indoor Crazyflie setup: 4 × ($240 + $95) + 2 × $240 = $1,820. That assumes two base
  stations, as in Bitcraze's own bundles; check what the space needs. The listed $4,050 bundle is
  the alternative.

No price is given here for extra 7-inch airframes, because I didn't open a priced page for the
full parts list this turn.

## 7. Files

* `feasibility/envelope.py`, with its output in `feasibility/envelope-output.txt`: every [env] number.
* `feasibility/plan_to_sitl_waypoints.py`: **SIM ONLY** converter. Its example output is in
  `feasibility/sitl_only_example/` (4 drones, warehouse-20, verified plan).
