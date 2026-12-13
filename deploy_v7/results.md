# Hook policy on the KUKA iiwa 14: deployment loop, simulated (2026-10-28)

Script: `scripts/kuka_hook_deploy.py` (export / sim / robot). Policy: `train_uncertain_T20z_bs_stop/model_last.pt`
exported to `policy_T20z_bs.npz` (numpy actor, max |diff| vs torch 2e-5). Runs: `sim_validation.sh`.

All rows: eval_set_T20z_500 cases 0-99 (belief error up to +-20 mm / deg per axis unless "exact belief"), LOW
impedance (210 N/m, 13.5 N m/rad), chunks 0.6 s + 0.4 s hold, kuka_hook_sim's iiwa. "Assembled" = declared done
while seated and passing the training model's pull test. 12-13 starts per 100 are invalid in the swing cell (the
gripper starts inside the fixture, or no IK).

| Run | Assembled | Main losses |
|---|---|---|
| kuka_hook_sim's own eval (reference), swing mount | 47 | joint-limit faults 33 (A6 27) |
| same, `train_uncertain_T20z_wnoise_stop` | 51 | faults 26 |
| deployment loop, no guards | 42 | faults 37; vs reference 8 / 13 discordant (p ~ 0.4) |
| deployment loop, guards (default) | 36 | faults 19; force/torque guard 19 (all with the gripper touching); joint guard 6 |
| guards, impedance centred at the flange (`lbr.move`) | 37 | same as hook-centred |
| guards, no null-space joint-limit avoidance (as Sunrise) | 26 | faults 25, joint guard 13 |
| guards, sensor: 0.3 kg unmodelled load, ~0.5 N bias, 0.3 N noise; `--calibrate` | 31 | load fit 0.30 kg at (10, -5, 60) mm (true 0.3 at (10, -5, 60)), residual 0.06 N |
| guards, wrench sign flipped | 0 | guards 48, never declared |
| guards, exact belief | 71 | guards 18 |
| hook_v6 mount (the hardware's), guards | 6 | faults A2 22-39, A4 26-41 |
| hook_v6, starts seeded along the reference path | 7 | faults A4 41, A2 22 |
| hook_v6, exact belief (seeded along the path) | 6 (25) | faults A2 61 (A4 41); 17-28 declared threaded, not seated |

Checks that hold in every run: belief frame, observation pose and hook-frame wrench identical to kuka_hook_sim's
policy interface (max diff 0 / 4e-8 / 1e-14); the loop's own seated/threaded judgement agrees with the simulator
100%; its pull test (8 mm up along base z) agrees with the simulator's on every seated declaration (the misses
are hooks threaded and caught 3-6 mm off the seat, which the seat criterion fails), wire force on the caught
hook -2.2 N.

Force guard: hook-eyelet contact alone peaks below 7.7 N / 0.24 N m (50 ms median); the gripper touching the
fixture (72% of swing-cell episodes, simulated gripper boxes) reaches 25 N / 5.8 N m. Defaults 15 N / 1.0 N m
stop only gripper-contact episodes (7 of 19 would have recovered).

Wrench sign on the hardware: 1,124 hook_v6 trials (sunrise-wrapper-abhay results/hook_v6_*): seated samples'
eyelet-frame f_z is 1.4 N below free-space samples at similar tilt (83% of seated samples), consistent with
sign +1 (Sunrise's getExternalForceTorque = force on the robot, the policy's convention). The same free-space
samples are offset ~4 N in x: calibrate the load model before running the policy.

## 2026-10-29: the new hardware mount (`sim_mount_v7.sh`)

Mount: hook frame (inside of the crook, shaft +z) at [-50/sqrt2, -50/sqrt2, 117.5] mm, ABC [0, 180, 0] on the
flange: the hook_v6 orientation (shaft along the flange axis, pointing back at it), 50 mm shorter, 50 mm off-axis.
Taught success flange pose [547.12, -257.88, 207.06] mm, [-94.03, 1.24, -179.90] deg, giving the true eyelet at
(585.26, -222.58, 90.41) mm, z up, x yawed 86.0 deg: (13.4, -20.4, -2.4) mm and -9.5 deg yaw from the hook_v6
eyelet. Sim: starts seeded along the reference path, gripper = a 14 x 14 x 16 mm clamp on the shaft top only.

| Policy | Belief error | Declared + pull test | Strict (seat <= 3 mm) | Joint-limit stops | Robot time p50 |
|---|---|---|---|---|---|
| bs_stop | exact | 94 | 33 | 5 | 16 s |
| k_stop | exact | 95 | 15 | 1 | 24 s |
| bs_stop | +-20 | 44 | 22 | 45 | 38 s |
| k_stop | +-20 | 45 | 23 | 46 | 33 s |

Threaded declarations end 3.1-4.4 mm from the seat (linking >= 0.98) and pass the physical pull test; on this
mount the hook settles further from the seat than in the swing cell (assembled seat p50 2.2-2.7 vs 1.1 mm).
| k_stop | x0.5 (+-10) | 79 | 22 | 15 | 16.5 s |

Calibration stations (tilts up to 45 deg, none about the vertical) reachable in every worker (10/10); with them,
k_stop exact belief, cases 0-19: 20/20 declared + pull test. Hardware stages: `hardware_v7.sh` (check, setup,
exact, half, full on eval cases 0-9), rehearsed end to end with FAKE=1.

## 2026-10-29 evening: HOOK_LOW instead of LOW (`v7_k_hooklow_*`)

With the BNC load data corrected (0.9 -> 0.193 kg, weighed), `hardware_v7.sh diag` at the lift station: the vertical
sag is gone (0.1 mm), but the flange still sits 20.0 mm off sideways at LOW, 4.3 at HOOK_LOW, 1.4 at HIGH, 0 in
position control (crook 16.8 / 2.4 / 1.1 mm): a ~4 N force the robot's model does not explain, which each policy step
would add again. At rest the robot reads 1-6 N, 0.4-1.4 N m with no load model, and no load model fits them (setup fit
residual 1.4 N, 0.31 N m), so the tare against the fitted model was refused. Sim, k_stop:

| Impedance | Force / torque guard | Belief error | Declared + pull test | Stops | Peak force max |
|---|---|---|---|---|---|
| LOW | 15 N, 1 N m | exact (0-99) | 95 / 100 | 5 | 26.0 N |
| HOOK_LOW | 15 N, 1 N m | exact (0-39) | 4 / 40 | 36 force guard (15-23 N) | |
| HOOK_LOW | 40 N, 3 N m | exact (0-39) | 40 / 40 | 0 | 23.5 N |
| HOOK_LOW | 40 N, 3 N m | x0.5 (0-39) | 39 / 40 | 1 joint limit | 23.9 N |
| HOOK_LOW | 30 N, 3 N m | +-20 (0-99) | 64 / 100 | 30 joint limit, 3 guard | 30.7 N |
| LOW (above) | 15 N, 1 N m | +-20 (0-99) | 45 / 100 | 46 | 20.3 N |

At HOOK_LOW the hook also seats fully (seat p50 0.6-1.0 mm vs 3.7 mm at LOW). `hardware_v7.sh` now runs HOOK_LOW,
30 N, 3 N m, tare limit 6 N / 1 N m, no load model (k_stop ignores the wrench; WM=... to load one), and `setup` skips
the load-model calibration unless CAL=1. The 45 deg calibration station is gone: in sim it took the A6 housing to
34 mm above the robot's base plane, and the setup run with it hit something.

## 2026-10-29 night: the table round the eyelet (`v7_k_hl_tbl_*`)

The eyelet's stem stands 10 mm deep in a table at base z 33 mm (user). Neither training nor kuka_hook_sim's cell has
it. On the robot (exact_20261029_195019) the policy pitched the hook 76 -> 86 -> 97 deg in two steps and the A6
housing came down to it (Clearance at the measured joints: 5 mm). `Clearance` (Menagerie's link meshes, exact at
given joints; one chunk ahead within 1.6 mm of the IK solution near the table) measures the arm's lowest point in the
sim; `table_limit` changes each action before it runs. k_stop, HOOK_LOW, 30 N / 3 N m:

| Table handling | Belief error | Declared + pull test, no table hit | Table hit | Nearest (p1) |
|---|---|---|---|---|
| none (measured only) | exact (0-39) | 0 / 40 (40 assemble) | 40 / 40 | -165 mm |
| none | +-20 (0-99) | 0 / 100 (63 assemble) | 97 / 100 | -195 mm |
| clamp: shorten rotation, then translation, 15 mm | exact | 9 / 40 (31 stuck to max steps) | 0 | 4 mm |
| project: take away the lowering part, 20 mm | exact | 40 / 40 | 0 | 9 mm |
| project, 20 mm | x0.5 (0-39) | 40 / 40 | 0 | 10 mm |
| project, 20 mm | +-20 (0-99) | 66 / 100 | 1 (its start was in the table) | 6 mm |
| project, 30 mm | exact | 40 / 40 | 0 | 20 mm |
| project, 30 mm | x0.5 | 39 / 40 (1 force guard) | 0 | 19 mm |
| project, 30 mm | +-20 (0-99) | 62 / 100 (13 max steps) | 1 (case 59, start in the table) | 15 mm |

The policy's strategy is a scoop: from the start's ~75 deg it pitches the hook to 117-127 deg (crook 15-22 mm above
the bar), then turns it back upright; the reference trajectory never exceeds 72 deg. Held near 90 deg by the limit
(5-6 limited steps per episode) it still gets in. The arm comes ~10 mm closer than the planned margin while in
contact. Starts closer than the margin are now skipped (robot) / counted as failures (sim). `hardware_v7.sh` runs
project with a 30 mm margin; on the robot each step's log shows the planned clearance and, when limited, the
policy's own action.

## 2026-10-29 night: contact-probe calibration of the mount and the success pose (`../probe/`)

The exact-belief run at 20:17 put the hook 5-7 mm inside the CAD eyelet on 25 steps with little real contact; no
rigid offset, mount yaw or seating error removed it, and the reference (demonstrated) trajectory overlaps the CAD
eyelet the same way (165 / 242 poses, up to 4.8 mm, tip arm against the bar). The mount's 117.5 mm was measured to the
outside of the crook: origin now 112.24 mm (5.26 mm wire). Calibration by contact probes instead:
`scripts/kuka_hook_probe.py` (threaded: 3 centres x 32 directions from inside the loop; outside: 6 starts x 10
directions from above) and `scripts/kuka_hook_calib_fit.py` (12 parameters: mount correction dh, seating offset ds of
the taught pose; contacts at separation 0, earlier steps clear; WarpContact separations; soft_l1).

Sim rehearsals (kuka_hook_sim's MuJoCo contacts, known errors), fit minus truth:

| Errors (mount; seat) | Probes | Translations | Rotations |
|---|---|---|---|
| (2, -1.5, 3 mm, 1, -2, 4 deg; 1, 3, -0.5 mm, 2, -3, 6 deg) | both sets | <= 0.24 mm | <= 0.2 deg, seat rx 1.6 |
| (-1.5, 2.5, -2, -2, 1.5, -5; -1, -4, 0.7, -3, 2, -8) | both sets | <= 0.13 mm | <= 0.08 deg, seat rx 0.8 |
| same | threaded only | <= 0.11 mm | <= 1.2 deg |

Contacts end at |separation| p90 0.06-0.09 mm, no free step inside. Stages `hardware_v7.sh probe-in`,
`probe-out`, `fit`.

## 2026-11-02: probe calibration on the robot: the crook is 31 mm from the flange axis, not 50

The first real probe run (2026-10-30, HOOK_LOW, 3 N / 1.2 mm stops) was not usable as recorded:
- the outside set stopped in free space every time;
- at HOOK_LOW the arm follows only ~50% of each step and sags 2.4 mm, so most inside stops were lag;
- the 12-parameter fit wanted a 13-17 mm, 20-45 deg mount change.

Re-probed at HIGH with lag-only stops (`probe-in --impedance HIGH --force-n 99`, `../probe/threaded_20261102_182844`, 96 probes, 620 steps). Following is ~97% per step. Two findings:
- **Stop poses aren't geometric.** After first touch the reported pose keeps moving 0.3-1.8 mm into the wall at 3-15 N/mm, which is the arm's own elasticity (Sunrise's pose comes from the motor encoders). The fit now keeps each translation probe's steps up to first touch (advance < 0.5 of the step) and drops the rotation probes.
- **The three centres disagree.** Alone, each centre fits the exact CAD with a seat offset alone (<= 3 poses > 1 mm inside, touches 0.2 mm from the surface). But the offsets swing with the centre's +-10 deg yaw: (+0.3, +3.5), (-1.7, +1.0), (-4.4, -1.3) mm. That's a rotation about the wrong point, with a lever error of ~19 mm.

Fit of the crook's distance from the flange axis plus a seat translation (z kept at 112.24):

| run | crook radius | angle (free xy) | seat offset (mm) | poses > 1 mm inside |
|---|---|---|---|---|
| 2026-11-02, HIGH | 31.3 +- 0.4 mm | -135.8 deg | (-1.8, +1.0, -0.7) | 3 / 397 |
| 2026-10-30, HOOK_LOW | 29.3 +- 0.5 mm | -136.4 deg | (-1.9, +1.2, -1.0) | 4 / 286 |

`hardware_v7.sh` now uses `--flange-to-hook -22.13 -22.13 112.24 0 180 0` and `--success-flange 546.04 -259.61 206.34 -94.03 1.24 -179.90` (the taught flange pose with the seat offset). The old belief had the eyelet ~19 mm off, enough to explain the failed exact runs. Scratchpad scripts: fit_radius.py, fit_by_centre.py, fit_touch_only.py. kuka_hook_calib_fit.py still has the old all-steps model.
