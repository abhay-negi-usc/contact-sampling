# v7 hardware test of the sim-only hook pipeline: working log

Started 2026-12-08. Goal: test on the real KUKA cell (v7 mount) a hook method trained/defined in simulation only:
a small ensemble of set-transformer registration nets (sim-trained), sim_modes (reference-free route modes) and the
RL assembly policy. The only real-world label: the success (assembled) relative pose.

Code: contact-sampling/scripts (uncommitted). Outputs: /home/rp/abhay_ws/sim_local/ (the external drive Elements1
has unreadable sectors; everything new stays on the local disk).

## Current conclusions

1. **Success pose = the simulation's definition** (user decision 2026-12-08). The hook's pose in the eyelet frame is
   the identity: the loop's top wire rests in the bottom of the crook (CAD clearance +0.06 mm; 1 mm higher = 0.94 mm
   into the wire), shaft vertical, hook plane square to the loop plane, crook mid-wire. sunrise-wrapper uses the same
   convention (its taught reference trajectory ends at the identity; contact-sampling's reference CSV is a byte copy).
   The policy targets it through --success-flange (= the flange pose that puts the hook there). If the calibration
   proves wrong, the data are recalibrated in post analysis.
2. **Calibration procedure**: hand-place the hook at the pictured pose, then `kuka_hook_seat_calib.py record / probe /
   fit`. The fit reproduces the accepted 2026-11-02 calibration from that day's probes (crook 31.19 mm at -135.9 deg
   vs 31.3 +- 0.4 at -135.8; seat (-1.82, +1.00, -0.64) vs (-1.8, +1.0, -0.7) mm; success flange within 0.04 mm).
3. **Rotation of the seat is not identifiable from these probes** (6-DoF fit on the 11-02 data: rx +11.8 +- 3.4 deg,
   correlation with y -0.98, success flange moved 26 mm). Default: translation-only seat; the rotation is the hand
   placement's. Tilted probe centres were added to the new protocol to test whether rotation becomes identifiable.

## Files
- Pictures of the success pose: /home/rp/abhay_ws/sim_local/success_pose/{views.png, sections.png, rotate.gif,
  frames/} (scripts/hook_success_pose_views.py; base directions from the 11-02 v7 calibration).
- Calibration: scripts/kuka_hook_seat_calib.py (record, probe [--sim/--fake], fit [warp | CPU grid]).
- Local copies of the 11-02 probe data and fits: /home/rp/abhay_ws/sim_local/v7_assets/probe/.
- Fit tests: /home/rp/abhay_ws/sim_local/v7_assets/seat_calib/test_*.json/png, sim_selftest_*/.
- CAD signed-distance grid cache: /home/rp/abhay_ws/sim_local/cache/eyelet_sdf_h0.2_400000.npz.

## Chronological log

### 2026-12-08 ~12:30 — frames and the success pose
- sunrise-wrapper: T_base_hole = T_base_flange_success * pose_flange_to_peg * inv(last reference waypoint = identity)
  (complex_assembly_motion.py:357, 375-378); success pose = last hand-taught waypoint (hook_assembly_waypoints_v2.csv
  last row = hook_v1's pose_base_to_flange_success). pose_flange_to_peg hook_v3-v6 (-17.5, -17.5, 167.3 mm,
  180, 0, 180) is nominal (never measured on v6).
- CAD at the identity: crook-to-wire clearance +0.06 mm (mesh), -0.23 mm by centrelines (hook wire r 2.63, loop r
  2.76); hook frame origin = the crook's inside bottom, crook outside bottom at z -5.26 mm (matches hardware_v7.sh's
  HZ = 117.5 - 5.26). October's hook_v6 frame fit put the taught seat at (+3.25, -1.29, -4.31) mm in CAD (-0.22 mm,
  also touching, elsewhere on the wire).
- v7 eyelet axes in base (11-02 calibration): eyelet x = base +y, eyelet y = base -x, eyelet z = base +z; origin
  (570.0, -236.7, 94.6) mm.

### ~13:00 — pictures and the calibration script
- hook_success_pose_views.py: four base-aligned views, two cuts (hook plane, loop plane), a rotating GIF with frames.
- kuka_hook_seat_calib.py fit on threaded_20261102_182844 (HIGH, lag-only, 96 probes): touch-only selection (steps
  before the first step from step 1 on with advance < 0.5, plus that step) keeps 397 of 620 steps, 65 first touches.
  Step 0's advance is meaningless (-1.4 to 2.1: measured from the commanded start). warp and CPU-grid contact
  models agree within ~0.1 mm (grid build 174 s, 0.9 GB peak).
- The old kuka_hook_calib_fit.py (12 parameters, all steps) on the same data gives a 45 deg mount rotation and a 90 mm
  success-flange shift: do not use it.
- 13:07: a global OOM killed a VS Code process while my first (whole-grid-in-memory) grid build ran next to another
  session's BNC replays. The grid build now goes slice by slice.

### ~13:40 — sim self-test of the new protocol (seat_calib/sim_selftest_1)
- `probe --sim`, injected seat (1.5, -2.0, 0.5 mm; 0, 0, 3 deg), crook (+2, -1) mm on the 11-02 v7 calibration,
  HIGH (added to the sim cell's impedance table at run time): 84 probes, all ended in contact, 415 steps kept, 75 first
  touches.
- fit - truth: xyz seat (-0.13, -0.07, -0.04) mm, crook (+0.11, -0.21) mm, the unmodelled 3 deg yaw notwithstanding;
  xyzrz: (-0.01, -0.05, -0.05) mm, yaw +0.36 deg (sd 1.4), crook (-0.01, -0.11); 6-DoF: yaw ok, rx ok (sd 1.3), ry off
  by 2.75 deg (sd 3.0, traded against x). -> `--seat-dof xyzrz` added; default stays xyz.
- Real 11-02 probes with xyzrz: yaw +4.7 +- 1.4 deg (3.3 sd), translations unchanged (-1.85, +1.01, -0.66): that day's
  taught seat was probably turned ~5 deg about z relative to the CAD (or the mount, indistinguishable here).
- record (typed pose; fake Sunrise) and probe (fake Sunrise, 3 probes) run end to end in the sunrise_wrapper env.

### ~14:00-14:30 — generalised into sunrise-wrapper-abhay (user: all geometries, part of that repo, documented)
- New package sunrise-wrapper-abhay/calibration/ (README.md there): `python -m calibration.views --geometry G`,
  `python -m calibration.seat record|probe|fit|selftest --geometry G`; settings config/calibration.yaml
  (defaults <- families hook/clip/BNC <- geometries; robot poses from config/geometries/*.yaml / assembly_config.json,
  hook_v7's in calibration.yaml); CAD copied to assets/cad/ (BNC plug as binary STL). Supersedes the two
  contact-sampling scripts.
- Generic CAD contact model: any mesh pair, hole SDF grid (slice-wise build, cached in results/calibration/cache/),
  torch or scipy. Robot I/O on this repo's kuka_sunrise; DryRunIO; VirtualIO (CAD obstacle + 0.3 mm/step arm sink).
- Checks: refit of the 11-02 probes = the accepted calibration (crook 31.06 mm, success flange within 0.04 mm);
  virtual hook selftest fit - truth <= 0.36 mm (the first version of VirtualIO compounded the sink: fixed); yaw NOT
  recovered with the sink (0.5 vs 3.0 deg, sd 1.3) -> default seat xyz stays; torch = scipy results.
- Clip: CAD clearance at the success pose -0.05 mm (design placement, merged-vertex load; naive load gave -3.8 mm);
  probe plan unverified (snap-fit seat). BNC: -3.41 mm at the success pose (cup floor into the post; known CAD
  mismatch), selftest centre not free -> provisional. `probe` refuses families with probe.verified false.
- Tests: calibration/tests/test_calibration.py (6 checks, all pass; `config` subset runs in the robot env).

## Next
- On the robot: place the hook (results/calibration/hook_v7/views/), then `calibration.seat` record -> probe -> fit;
  update hook_v7's poses (config/calibration.yaml) and SUCC/R in a local copy of hardware_v7.sh.
- Clip / BNC: choose free probe centres with selftest before any robot use; BNC needs the new CAD.
- On the robot: record (hand-placed seat) -> probe (~85 probes, ~30 min at HIGH) -> fit -> update SUCC (and R) in a
  local copy of hardware_v7.sh.

### 2026-12-08 ~14:45-15:30 — calibration applied (step 1), sim data path (step 3 start)
- User fit (results/calibration/hook_v7/20261208_143606, 84 probes): seat (-1.94, +0.92, -0.42) mm sd <= 0.06, crook
  (-21.63, -19.60) mm = 29.2 mm off-axis (11-02: 31.3), first touches |s| median 0.35 mm. Success flange
  543.54 -263.31 204.87 / -95.19 3.13 -179.08 (rotation = the hand placement's). Eyelet frame vs 11-02: (-1.1, +2.6,
  -0.3) mm, ~2 deg. -> config/calibration.yaml geometries.hook_v7; local launcher copy.
- Local deploy copy (drive failing): /home/rp/abhay_ws/sim_local/v7_deploy/{deploy (policies, eval sets, arm points,
  hardware_v7.sh, campaign_v7 episodes), bench_nominal, envs/hook_fri (uv venv, works)}. hardware_v7.sh there: D local,
  HOOK_DEPLOY_DIR exported (kuka_hook_deploy.BULK now reads it), FPY local, MOUNT/SUCC = the new calibration (MOUNT
  written out: x != y). FAKE=1 exact rehearsal OK. (My rehearsal left its fake FRI driver running holding UDP 30200 and
  /dev/shm/cable_assembly_fri_keep_30200*: killed / removed.)
- Mount (user): flange - spacer - hook, no force sensor. Configs agree: z 112.24 = 117.5 mm measured flange face to
  crook outside bottom - 5.26 mm wire; wrench = joint-torque estimate; payload 0.193 kg (adapter + hook, weighed).
- 2026-12-08 14:37: my un-dry-run probe test connected to the robot during the user's calibration (no motion; set
  CART_IMP HIGH; close() ended ROS2ClientV2). Rule saved: never run robot-connecting commands.
- kuka_hook_deploy.py sim: new --save-episodes (cmd_robot's episode format + T_true, belief error, sim record).
  Pilot, policy_T15y_v7cell_it500, eval_set_y15 cases 0-9, new mount/success: at sim default impedance LOW 6/10 (3 A2
  joint-limit stops); at the hardware settings (HOOK_LOW, 250 N / 30 N m, table 33 mm) 10/10, robot time 22-34 s.
  Sim wrench is clean (free |F| ~0): the real FRI offset/noise model is still to be fitted from campaign_v7.

### 2026-12-08 ~22:40 — window, threaded hook, state before the zero-shot test (session 3a)
- `calibration.seat` probe/fit default recency window raised from 60 min to 24 h (user request; `--seat-max-age-min`,
  `--probes-max-age-min` default 1440). Both now resolve to the user's 14:36 calibration (20261208_143606), which is
  already in the local hardware_v7.sh (MOUNT/SUCC) and config/calibration.yaml.
- The only post-calibration run is the 14:58 FAKE=1 rehearsal (robot_v7/exact_20261208_145837): no real check yet.
- kuka_hook_deploy (exact/half/full) never checks engagement: its first motion is a LIN to 100 mm above the case start,
  which from a threaded seat would pull through the loop. Unthread by hand (`./hardware_v7.sh guide`) first. The
  campaign stages' start check disassembles along sunrise-wrapper's hook_v6 paths, unverified on v7.
- The sim-only ensemble for the hook is not built yet (step 3 of the plan: wrench model, bulk rollouts, training, gate).

### 2026-12-08 ~22:55 — disassembly script; flange distance (session 3a)
- New `python -m calibration.disassemble --geometry G` (sunrise-wrapper-abhay, sunrise_wrapper env, ROS2ClientV2):
  peg pose in the calibrated hole frame -> nearest reference-path pose (refuse if > 10 mm+0.5 x deg) -> reversed path
  in chunks of 6 at HOOK_LOW, speed 0.05, stop on lag > 6 mm or |F| > 40 N -> lift 60 mm along hole +z.
  Dry run and fake-Sunrise rehearsal OK (no robot).
- CAD check: the taught hook path (hook_assembly_waypoints_v2_ideal_trajectory.csv), expressed against the CAD seat,
  penetrates the eyelet by up to 2.48 mm over poses ~60-220 (taught on the v6 seat, ~(3.25, -1.29, -4.31) mm from the
  CAD seat). Corrected path data/kuka_assembly_waypoints/hook_v7_assembly_path_cad_clear.csv: v6 offset ramped in over
  the last 30 poses + gradient push-out: >= 0.30 mm clear except the seat (0.06), corrections <= 6 mm. Default for hook_v7.
- Flange face to hook outer end (crook outside bottom): 117.50 mm along the flange axis (CAD with the configured mount:
  112.24 + 5.26 mm wire), 29.2 mm off the axis at (-21.6, -19.6) mm; hook CAD spans 44.5-117.5 mm from the flange.
  The 117.5 is the user's measurement fed into the mount (the fit does not estimate z), so it is a consistency check.

### 2026-12-08 ~23:45 — FRI in Cartesian impedance (session 3a)
- 23:23 robot `exact` case 0 ran with LBRServer in POSITION: contact forces 68 / 154 / 106 N (force limit was 250);
  the user reports the hook moved -> recalibration. Disassembly run 23:17 (calibration.disassemble): fine, |F| <= 5.9 N,
  lag <= 2.5 mm.
- With LBRServer in CARTESIAN_IMPEDANCE, cable-assembly's IiwaFRIArm (guard added 2026-11-11, after the Nov hook runs)
  refuses unless robot.compliance_controller = kuka_impedance. kuka_hook_fri.fri_config now sets that (plus
  robot.fri.cartesian_impedance.stiffness, default KUKA's 2000/200; `--kuka-stiffness` to match the pendant) whenever
  --control-mode is CARTESIAN_IMPEDANCE (the default) on the real robot. The backend's load-data check is disabled
  (robot.payload mass 0: the iiwa's ~4 N unexplained rest force exceeds its 0.95 N threshold for 0.19 kg); FriIO keeps
  subtracting the hook's weight itself (robot.fri.hook_payload). Under kuka_impedance the backend starts paths from
  the measured joints. Fake rehearsal unchanged (fake keeps admittance): OK. My rehearsal's fake driver (pid 273783) and
  its /dev/shm/cable_assembly_fri_keep_30200* removed afterwards. Backup of the old file in the session scratchpad.

### 2026-12-08 ~23:55 — 23:39 re-calibration applied (session 3a)
- User re-calibrated after the 154 N contact: results/calibration/hook_v7/20261208_233054 (84 probes, 83 touches).
  Fit (seat xyz + mount xy): seat (-2.04, +0.92, -0.41) mm sd <= 0.06; crook (-20.73, -19.28) mm (mount correction
  +0.90 +- 0.52, +0.32 +- 0.40 vs 14:36: the hook did not move measurably on its mount); first touches |s| median 0.28,
  p90 0.83, none clear > 1 mm. SUCC 554.10 -267.87 205.63 -79.37 2.81 -180.77: the hand-placed seat is turned 15.8 deg
  about the hole z from the 14:36 one (A -79.37 vs -95.19). Yaw-free refit (scratch fit_rz2): rz +6.3 +- 1.9 deg further,
  not back toward the old yaw (yaw from probes is biased by arm sink in the selftest; weak evidence) -> likely the
  eyelet turned on its post in the 154 N contact. Applied to config/calibration.yaml and local hardware_v7.sh.
- My yaw-free refit first overwrote the user's fit.json/png (seat fit ignored --out-dir): restored by re-running the
  default fit (identical to the digit); `fit` now honours --out-dir.

## 2026-12-09 04:30 — failure analysis, run 20261209_032151_paper_edge (12/17 assembled)
- Successes: estimate within 0.7–2.8 mm and the policy seats in 13–18 assemble steps.
- **A. Estimate locks onto the wrong y (trials 3, 9, 11).**
  - The final belief is off by 17–27 mm, mostly in y, while P reads 1.0.
  - The estimates jump between y ≈ +11, −4 and −14.
  - In 3 and 9 the contact fraction during exploration was low (<5% of samples ≥ 6 N).
  - The late correct estimates (trial 3: 4.2 mm) hit the x bound and were rejected.
- **B. Observation runs out the clock (trials 5, 8).**
  - Truth x = +5 against an x bound of ±6, so good estimates (1–3 mm) sit on the edge and are rejected.
  - In trial 8 the first two passes got only 8 contacts each.
  - That means 2 re-observations, 220+ steps, and a timeout before the policy runs.
- **The policy doesn't stall at a fixed point; it limit-cycles.**
  - From a wrong belief it repeats approach attempts: about 60 mm of path per 10 steps, but small net motion.
  - It stays 15–25 mm from the eyelet with |F| < 6 N, so the estimator gets no new contact to correct with.
  - It ends on a timeout or on the envelope guard (rz 38–42°).
- The controller itself doesn't fault: no faults, singularity undos or pauses.

## 2026-12-09 05:00 — wider estimator box + longer exploration noise (campaign-paper*, untested on hardware)
- **The estimator's search box** is now ±10 / ±22 / ±6 mm (was ±6 / ±18 / ±3); particles stay at 4096.
  - Offline replay on run 032151, whole contact set, 4096 particles:
    - estimates hitting the box edge drop from 4/17 to 2/17;
    - trials 4 and 8 are now non-edge and correct (2.2 / 2.8 mm);
    - trial 11 is off the edge but still about 11 mm off in y;
    - trials 3 and 9 stay wrong (the y sign is wrong);
    - the successes are unchanged.
  - 16384 particles is about 4× slower with the same result, so it was dropped.
- **Exploration noise:** the new kuka_hook_smc option `--obs-noise-hold P` keeps full noise to path progress P, then fades it linearly per waypoint to 0 at the seat.
  - Previously the decay of 0.6 was evaluated at each chunk's start, so the second chunk (by the eyelet) ran with no noise.
  - With P = 0.6: y SD 15 mm throughout chunk 0, then 13.5 → 0 mm through chunk 1.
- **Trial limit:** --trial-s 300 → 400.

## 2026-12-09 11:40 — run 043958 (wider box + noise held to 0.6): 6/11 assembled
- Paused since about 05:30 at trial 11 (torque 8.1 N m), waiting at the operator prompt.
- **Failures.**
  - Trial 0: estimate 3.6 mm, but the policy left its envelope after the re-approach (z 38.8 mm, rx −38°).
  - Trial 4: estimate 2.1 mm, timed out before the policy ran (3 passes, 259 steps, then a 202-chunk retrace).
  - Trial 6: wrong estimate, 18 mm.
  - Trial 8: timed out; only 38 contacts and a 10.9 mm estimate.
  - Trial 9: wrong estimate, 26 mm (this case also failed in the previous run).
- **Bug fixed:** retrace targets included every earlier pass and their retraces, because retrace records carry n_samples. Both retraces now use only steps[pass0:].
- **Oracle-rotation replay** (xyz with the TRUE rotation) and 6-DoF replay: neither fixes trials 3/9/11 (032151) or 6/8/9 (043958). The rotation mismatch is not the cause.
- **Likelihood at the TRUE pose:**
  - good trials: 88–100% of contacts within 3 mm of the CAD at truth;
  - bad trials 3, 9, 11, 9: only 11–37%;
  - so these contacts touched geometry not in the CAD.
  - The hook was 13–37 mm to the side of the eyelet when they happened; the fixture's side lanes are suspected (see hook_v4 lane aliasing).
  - The wrong estimates fit only 57–66% of contacts and put 11–254 units of free-space penetration in (good trials: 0).
  - Trial 6 is different: true ambiguity (contacts at one spot, 99% fit at truth, competing y peaks).
- **Longer noise:** median contact fraction fell (~0.07 vs ~0.12); exploration and retrace take longer in the successes (100–136 / 70–88 steps).

## 2026-12-09 12:30 — fit check + y noise 8 mm (campaign-paper*, untested on hardware)
- **Fit check:** kuka_hook_smc fit_stats / --est-fit-min / --est-free-pen-max.
  - The server returns the fraction of contacts within 3 mm of the CAD at the estimate, and the free-space penalty.
  - Estimates.\_apply refuses a misfit estimate: it is logged as MISFIT and the belief stays.
- **Thresholds:** offline on all 105 estimates from 56 hardware trials tonight (first 30 contacts and all contacts):
  - fit < 0.75 or penalty > 10 refuses 1/75 right estimates (< 4 mm);
  - the wrong ones (≥ 6 mm) that pass the current P ≥ 0.9 / not-on-edge gate drop from 6 to 1;
  - the one left is 043958 t6, a genuine ambiguity (fit 1.0).
  - 0.85 / 5 would refuse 6/75 right estimates for no extra catch.
  - Launcher: --est-fit-min 0.75 --est-free-pen-max 10.
- **Noise:** --obs-noise-hold removed (back to decay 0.6); y noise SD 15 → 8 mm (--explore-traj-std 3 8 6 3 3 3).
- **Known limit:** a refused estimate keeps its foreign contacts in the pool, so later estimates in that trial may stay misfit, ending in re-observation, then timeout or the prior. That is a safe failure but not a recovery.

## 2026-12-09 13:40 — review of all hardware data, Nov 3 – Dec 9 (about 380 trials); root cause revised
**Results by campaign**
- Nov 3, exact belief, policy alone: 93/100.
- Nov 3–4, unc5 (±5 mm / ±5°), policy alone: 71/93; 71/83 without the 10 approach/skip failures.
- Nov 4, smc5: 13/15.
- Nov 6, smc_y15 (y ±15 only, rotation exact, position control): 90/107; the best three runs 40/42.
- Dec 9, paper_edge (x ±5, y ±15, rotations ±5°, all at the edge; impedance 2000 N/m): 30/55. SMC runs 26/42, ensemble runs 5/14.

**Dec 9 SMC failures (16 of 42)**
- 6: a wrong estimate was accepted.
- 3: no estimate was accepted.
- 4: timed out before the policy ran.
- 3: the policy failed with a good estimate.
- The policy ran with an estimate under 5 mm in 28 trials and assembled 25. With an estimate of 5 mm or worse: 1/11.
- November, by comparison: 13/18 assembled even with a wrong estimate. The policy alone covers y ±15 when the rotation is exact.

**Root cause, revised: a force-reading offset, not foreign geometry and not the rotation error**
- The "contacts" the CAD cannot explain at truth:
  - 6.4–7.0 N, just over the 6 N threshold;
  - hook 7–20 mm from the CAD (free space);
  - force direction nearly constant (coherence 0.84–1.00).
- Settled free-space |F|:
  - December: median 3.4 N, p99 7.2 N, 5.0% at or above 6 N.
  - November: median 2.7 N, p99 6.3 N, 2.0% at or above 6 N.
- False share of all samples at or above 6 N: 21% in December, 7% in November. More than 30% false in 6 of 29 trials.
- The offset depends on the arm's orientation and configuration, so the same cases fail repeatedly (cases 9 and 11 failed in both runs).
- Impedance mode runs the backend payload at 0 with the weight subtracted in FriIO; the tare leaves about 3 N.

**Remedies replayed offline** (29 trials, whole contact set, box 10/22/6)

| Variant | Estimates < 3 mm | Wrong (≥ 5 mm) | Wrong and accepted |
|---|---|---|---|
| 6 N as recorded | 69% | 7 | 4 (1 with the fit check) |
| 8 N | 78% | 4 | 2 |
| 7 N + gravity correction | 74% | 3 | 2 |
| 6 N + gravity correction | 89% | 3 | 0 |

- The gravity correction is F −= A (g_hook − g_hook,start) + b, fitted on the free-space settled samples of the even trials.
- On the held-out trials, 6 N + gravity correction gives 92% under 3 mm.
- Files: scratchpad bias.py, thr_replay.py, bias_A_settled.npy.

**Policy facts**
- policy_T15y was trained with goal error ±(10, 15, 10) mm and ±10°, and a wrench bias of ±4 N.
- The paper_edge offsets are inside that range, but a policy-alone baseline on paper_edge was never run on hardware.

## 2026-12-09 14:20 — the user reports the eyelet has moved; dating it
- **In place through trial 10 of run 043958 (05:27).**
  - Trial 10 seated at [0.8, −2.6, 0.6] mm in the calibrated frame and passed the pull test (0.14 mm).
  - The successes of run 032151 and trials 1–7 of run 043958 seat within about 2 mm of the calibration.
  - Eyelet-pose fits to firm contacts only (≥ 8 N, box 8/8/5 about the calibration) put every trial from 03:25 to 05:11 within about 2–3 mm, with fit 0.97–1.00.
  - So the eyelet move does not explain the earlier failures.
- **Most likely move: trial 11** (case 11, started about 05:28).
  - At step 147 the torque reached 8.1–8.6 N m. That is twice the previous maximum (4.1 N m) and 3× the successes' (≤ 2.6 N m).
  - The 6 N m limit tripped late, with overshoot.
  - The hook was 15 mm above the eyelet, levering (rotated −12 / 30 / 0°).
  - The arm then held that pose for 6.5 h at the operator prompt.
  - At 11:48 the model-based reset failed (no FRI cycle for 6455 s) and the hook was taken out by hand.
  - The data can't separate the torque event from the hand removal.
- **Exclude trial 11's data.** Recalibrate (seat record, probe, fit) before the next run.

### 2026-12-09 19:10 — exploration noise back to the paper's (hook_v6) schedule (user)
- hook_v6 (sunrise-wrapper complex_assembly_motion._apply_smooth_exploration_noise): per chunk (0.6 of the path from
  the waypoint nearest the current estimate) smooth noise SD 3/15/6 mm, 3/3/3 deg, anchors every 10 waypoints, z only
  downward, x max(0, 1 − progress at the chunk's start / 0.6) x max(0, 1 − t / 300 s) (noise_time_decay_zero_at_fraction
  2.0 x trial_time_limit 150 s, wall clock from the trial's start).
- The campaign's observe() already had the per-chunk / progress part; it differed in y SD (8 mm since 13:40) and the
  time decay (step count, restarting each re-observation pass). kuka_hook_smc: --explore-traj-time-s S (wall clock from
  explore_episode's start, across all passes; default off = old behaviour). hardware_v7.sh paper stages:
  --explore-traj-std 3 15 6 3 3 3 --explore-traj-time-s 300.
- Remaining difference by design: the paper noises every chunk until the seat (its estimate-and-execute loop IS the
  assembly); here the policy assembles noise-free after the observation.
- Also on by default in the paper stages since 18:42: --wrench-gcorr hook_v7_gcorr_20261209.json (GCORR=0: off).
- 19:20 hardware_v7.sh defaults (user): POLICY = policy_T15y_v7cell_it500.npz (was policy_T20z_k); the hook_v6 noise
  (NOISE = --explore-traj-std 3 15 6 3 3 3 --explore-traj-decay 0.6 --explore-traj-time-s 300) in every SMC campaign
  stage (moved from the paper-only extras into $SMC; NOISE="..." overrides). Expanded command checked with an echo copy.

### 2026-12-09 19:50–20:50 — why the policy leaves its envelope; fixes (user: "implement all")
- 7 envelope stops since the guard: 5 with belief errors 16–25 mm (policy chases a phantom eyelet, the real one
  twists the hook to rz +38..46°), 2 with good estimates (04:39 t0 2.7 mm rx −38°; 18:57 t0 1.4 mm rx −31° after 114
  steps flipping between two saturated actions). Saturation (~93 % of action components at the clip, sign flips ~25 %)
  and the table limiter (~30 % of steps) are the same in successes and failures; in the original sim training too
  (action_saturated 0.97–0.99, policy std 7.5 vs the [-1, 1] clip → bang-bang mean actions).
- policy_envelope.json: lo rx −24.72 → −35 (allowed −40 with the 5° margin); real successes reached −33..−37 before the
  guard existed. Backup in the session scratchpad.
- Estimator: gravity correction already on by default (hardware_v7.sh GCORR).
- Retrain (fine-tune of model_500 = policy_T15y_v7cell_it500, the original run's settings: sim_local/hook_rl_v7dr/
  run_dr.sh; init checkpoint copied off the failing drive). New hook_rl_env / train_hook_rl options (default off):
  --dyn-friction LO HI, --dyn-weld-tc LO HI (weld softness), --dyn-torquescale LO HI (rotational softness; per
  episode on the shared model before each env's physics), --action-rate-cost C (reward − C |a_t − a_t−1|²),
  --offset-bank (real free-space wrench offsets after the gravity correction added to the observed wrench, 5 samples
  per policy step). Runs (2,000 iterations, DR friction 0.3–0.9, weld tc 0.01–0.02, torquescale 5–20, offsets):
  this PC dr_off_ar005 (action-rate 0.005, 16 workers), gpu1 dr_off_noar (no action-rate, 14), gpu2 dr_off_ar02
  (0.02, 12). Remote needed cable-assembly's iiwa14.py staged (~/jobs_scratch/cable-assembly). Adaptive lr pinned at
  its 1e-6 floor after ~30 iterations (KL 0.027 > 2 x 0.01), as in the original fine-tune.
- eval_hook_rl.py: --plain / --dyn-* / --offset-bank / --envelope; per-episode flip_rate, believed-frame pose range,
  envelope steps. pipeline_eval.sh: all four policies x {plain, real-like} on eval_paper_edge_600 (600 paper-edge
  cases). it500 plain smoke (40 nominal episodes): success 1.0, flip rate 0.22 (robot 0.25), rx p5 −29.3.

## 2026-12-09 22:40–23:05 — model-based assembler test (sim) + real failure attribution

Q (user): is the policy the problem; is there a model/optimization-based controller to test instead?

- DR fine-tunes (dr_off_ar005 / noar / ar02) vs it500 on 600 paper-edge cases: all 0.99–1.00 plain and 0.987–0.998
  real-like; only ar02 lowers flips (0.21 -> 0.14). The sim does not reproduce the robot's failures.
- New: eval_hook_rl.py --controller {policy,reference,field} (PathTracker: pure pursuit of a path in the BELIEVED
  frame, direction-preserving step scaling, declares at the path end; backup eval_hook_rl.py.bak2).
  sim_local/hook_rl_v7dr/plan_field_paths.py: goal-field paths (validate_goal_field.solve; 421/600 starts outside the
  field's tube go straight to the exit pose first) -> field_paths_600.npz, all 1.84 mm predicted clearance.
- reference (the paper's hook_v6 demo path): 0/40 even at zero error — 167/242 waypoints penetrate the v7 CAD by up to
  2.5 mm (a near-constant offset: a frame mismatch v6 -> v7); stalls 9.2 mm from the seat. Dropped.
- field vs it500 (eval_ctrl/): err scale 0 / 0.2 (1,3,0,1,1,1): field 1.00 / 0.995 real; scale 0.4 (2,6,0,2,2,2) and
  1.0: field 0.00, it500 0.99. Single-axis tolerance of field: x 4 mm, y 3 mm (4: 50%), z 2 mm, rotations >= 3 deg ok.
  Robot-like residual (rotation 5/5/5 uncorrected, translation U(+-2)): field 0.987 plain / 0.968 real, it500
  0.997 / 0.985. field: no search, so it needs the SMC translation within ~3 mm.
- Real trials 2026-12-09 (63, campaign_v7): SMC est_err <= 3 mm -> 28/33 assembled (fails: 3 timeouts, 1 A4 joint
  guard, 1 envelope guard); est_err > 3 mm -> 7/30 (most failures have est_err 10–27 mm: estimator misses). est_err_deg
  is 8.66 in every trial: the campaign runs --est-axes xyz, the 5/5/5 deg rotation error is never corrected.
  => dominant failure = estimate, not the assembler. 223511 (new user run): 4/4 so far.

## 2026-12-09 23:00–00:30 — estimator gate, field assembler, speed-ups (all opt-in flags; the live 223511 run untouched)

Run 223511 (user, 22:35, it500 + SMC + gcorr): 12/14 so far. Median protocol time 222 s vs the paper's 84 s
(hook_v1 70 trials: median 84 s / mean 100 s, MIP 3.7 s per call, 6 calls, blocking). Ours: SMC 6.9 s median per
estimate (background), observation 144 s, retrace 25 s, policy 20 s. Every step = 0.6 s chunk + 0.4 s hold + ~0.1 s
(no samples are recorded in the hold: the labels do not depend on it).
Failures: trial 11 — the right estimate (0.7 mm) refused at P 0.83 < 0.9, the 3rd pass got no contacts, the policy then
assembled in the PRIOR (15 mm off) -> envelope guard. Trial 13 — wrong lane (y +2.9 vs -15) at P 0.98-1.00, three
agreeing -> the early stop settled on it -> envelope guard.

New (kuka_hook_smc.py, backups .bak7/.bak8; hook_disassembly_planner.py .bak; kuka_hook_campaign.py .bak3;
kuka_hook_newton.py .bak):
- rival_stats in estimate_local (GN from a 3x9 x/y grid + SMC modes; rival_dll = loglik margin over the best optimum
  > 5 mm away); --est-rival-min gate; replay records fit/free_pen/rival; replay --gcorr --obs-only.
  Replay (21 trials so far, smc_gate/analyze_gate.py): rival >= 5 takes the observation's wrong-lane beliefs 2 -> 0,
  3-8 mm 3 -> 1, no-estimate 7 -> 11 (handled by re-observation / fallback).
- --assembler field (assemble_field; Planner.plan_assemble): Newton case 0 seated 0.59 mm (rotation 8.7 deg: rotation
  not estimated) in 1 plan.
- speed: --chunk-s/--settle-s (apply_timing), --obs-speed (continuous observation, follow_poses segments of --obs-seg),
  --field-speed (streamed field plan), --obs-stop-rival (early stop needs no rival lane), --obs-fallback-p (latest
  unambiguous estimate instead of the prior), reapproach skipped with --no-retrace; NewtonIO.follow_poses.
- Newton on gpu1 (~/jobs_scratch/envs/newton_hook venv; newton_test.sh, real time, no viewer): A_base / B_fast_policy /
  C_fast_field, cases 0-5, running.

## 2026-12-10 ~00:50 — mode-aware observation ON by default (user)
--obs-quiet-accepted and --obs-mode-stop default True (BooleanOptionalAction; --no-... turns off; backup
kuka_hook_smc.py.bak10). Every campaign/Newton run with --explore-mode reference now: no exploration noise once an
estimate is accepted; the observation ends on an accepted belief when the hook is threaded (assemble from there, no
retrace/re-approach) or missed (past the reference threading waypoint + 10, unthreaded, in contact -> goal-field
retract at --recover-speed 30, then the policy). Also: hardware_v7.sh est-gate 0.9 -> 0.8 (bak6); plot failures no
longer abort an estimate. Newton so far: C (fast + mode stop + streamed field) 5/6, median 48 s vs A 79 s; the policy
+ mode-stop path (B) still running — the recover-then-policy path is not yet exercised in sim.

## 2026-12-10 ~01:30 — estimator caps (user): 1024 particles, <= 150 contacts, <= 200 free-space
hardware_v7.sh campaign-paper* extras now pass --est-max-samples 150 --est-free-max 200 --est-particles 1024 (bak7);
serve warms up at the run's particle count (HOOK_EST_PARTICLES; kuka_hook_smc.py.bak11). Mode-aware defaults reverted
to OFF (Newton: policy + mode stop 2/6; the policy declares at once from a threaded / path-end pose; field 6/6).
Replay of 223511 (17 trials, 92 observation estimates, gcorr, gpu1 idle): time median 5.7 -> 2.7 s, p90 12.5 -> 3.6 s
(x2.1 paired); error median 2.32 -> 2.39 mm; final observation belief at gate 0.8: <=3 mm 12 -> 13, 3-8 1 -> 0,
wrong 2 -> 2, none 2 -> 2. The 13 estimates that moved > 3 mm are all early, P <= 0.74 (refused either way).
All 8 runs' rival replay (50 trials): rival >= 5 wrong-lane beliefs 3 -> 1 with no good belief lost; >= 20: 0 but 2 lost.

## 2026-12-10 — table limiter FIX A (user): exact chunk clearance
kuka_hook_deploy.table_limit(joints=...) + sent_joints(): every accept/reject decision uses the WHOLE ARM's clearance
at the joints the robot will run (ModelMatch shift applied, the IO's ArmPlanner over the chunk); the old wrist-only
approximation only gives the projection's search direction. run_episode passes it (on by default; backup
kuka_hook_deploy.py.bak4). Extra cost 12 ms per unlimited step, 30-70 ms per limited one.
Replay (trials 4 and 1 of 002408): exact predictions sit 0.3-3.7 mm below the old ones, closer to what happened.
But over 518 low or limited assembly steps (both runs) the arm still ends below the exact prediction: median -2.2 mm,
p10 -8.5; by the contact force after the chunk: < 3 N -1.6, 3-8 N -3.0, > 8 N -7.9 mm (impedance deflection under contact,
not modelled). Fix A alone slows the ratchet but does not stop it; B (floor kept at the margin) or a force-aware buffer needed.

## 2026-12-10 ~10:00 — review of run 20261210_031423_paper_edge (stopped after trial 8, 03:53)
- 7/9 assembled (6 seated; t4 declared+pull-caught but seat 3.0 mm, assembled in the prior). Median success 230 s (vs 124 s in 024134, same cases 0–8).
- Config diff vs 024134: prior x box ±15 → ±10. Edge-refused estimates 23 → 40 (31 pinned at x = −10); every trial needed ≥1 re-observation (15 total vs 9) → exploration 89–178 steps = ~75% of trial time. Assembly itself 14–88 steps.
- t7 (case 7, failed in 024134 too): barely touches the eyelet (11–16 samples ≥6 N in 210 steps); estimates P 0.25 / 0.68, rival −0.3 (y+19 equally good) → never accepted → prior (15.8 mm) → rz envelope guard.
- t8 (case 8, seated in 024134 in the prior): estimate 1 accepted at 1.3 mm (rot 8.7° uncorrected); policy then swung ry 84→14° and rz to −37° with saturated actions; first 8 steps table-limited (30 mm); ry envelope guard. Policy failure with a good belief.
- No trials nulled (Fix A): 0 table refusals; 101/354 assembly steps table-limited.

## 2026-12-10 ~10:10 — trial time + offline estimator-ideas replay (started)
- Time per trial (start-to-start, median): 148–202 s in the 6 runs since 22:35 Dec 9; 266 s in 031423. Observation dominates (90–138 s median), retrace ~24 s, assembly 21–59 s, reset 13 s.
- Run 031423 is still alive: trial 9's reset failed (arm 10 mm from table) and it has waited at the OPERATOR prompt since 03:57. Launched with --obs-sweep-y 15.
- Eyelet-motion check: T_true is constant across runs; final pose of declared+pull-caught trials (87) in the true eyelet frame: MAD 0.6 mm; run means y +1.0 (002408), −1.4 (031423); z +0.7 → −0.3 from 23:35 Dec 9. Good live estimates' bias: y +1.4 in 002408 (agrees), +0.3 in 031423 (disagrees). Hand removals: 002408 ep 1, 2, 4 + 60 N approach at ep 5. Truth uncertain by ~1.5 mm in places → score right ≤4 / wrong ≥8 mm; per-trial suspect flag in analyze_ideas.py.
- Assembled in the prior (no accepted estimate): 6/20 succeeded vs 80/110 with an estimate (15 runs, 130 trials).
- New offline-only module contact-sampling/scripts/smc_ideas.py (imports kuka_hook_smc unchanged). Configs on all 130 trials (1113 live estimates), local GPU with a SIGSTOP watchdog on campaign activity: A live (±10 x) + probes (held-belief fit/free_pen/dll = revocation, prior check) + trim (inlier re-estimate on edge/misfit), B x ±15, C Student-t nu 1, D 6-DoF. Out: sim_local/v7_deploy/smc_gate/ideas/. gpu1 too slow (shared with b2's BNC robust RL); its attempt killed.

## 2026-12-10 ~11:50 — estimator-ideas replay results (130 trials, 1113 estimates; analyze_ideas.py)
Belief at the end of observation under the live rule (right ≤4 / mid / wrong ≥8 / none), all trials:
- A live (x ±10): 82 / 7 / 11 / 30; edge 19%.  B x ±15: 74 / 8 / 15 / 33 (worse).  C nu 1: 79 / 9 / 13 / 29, edge 12%, first right accept step 32 vs 38.
- D 6-DoF: 26 / 2 / 6 / 96 accepted; rotation of accepted right estimates 8.4° vs the belief's 8.7° (no gain), 4.4 s each.
- rival ≥ 5: wrong 11 → 7 but right 82 → 71.  Trim (inlier re-estimate on edge/misfit): 6 would-be accepts, 0 right, 5 wrong → useless.
- Revocation: accepted WRONG beliefs fit the later contacts (fit median 0.96, free_pen 0), so free_pen/fit rules revoke ≤1/20 wrong trials. Not separable.
- 11 eyelet-motion suspects (accepted fit ≥0.9 estimates' median |dx| or |dy| > 2.5 mm); clean subset (119) gives the same ordering.
Conclusion: keep live settings; nothing here is worth an opt-in flag.

## 2026-12-10 ~11:50 — SMC on the paper's hook_v1 data (smc_paper_hook_v1.py)
- Paper prior: no box; offsets x ±5 / y ±15 / rot ±5 (= paper_edge).
- v1 contacts fit the CAD poorly: best pooled pose (identity orientation; 24 right-angle orientations tried) g = (−3.9, +1.7, +3.8 mm, 5.3/5.5/2.1°), only 74% within 3 mm (v7 right estimates ≥90%). v1 mount A=0 vs v3+ A=180; v1 side lanes 5 mm lower.
- Held-out trials 12–69, box centred on g: final xy MAE SMC 11.7 / 7.7 mm vs paper MIP 1.53 / 0.97; 76% of estimates at the edge, fit median 0.72. CAD mismatch: says nothing about v7.
- Next: the reverse test — paper estimator with a v7 contact map on v7 data (below).

## 2026-12-10 ~12:00 — v7 contact map + paper estimator (A0) on v7 data
- Export: contact-sampling/scripts/v7_export_paper.py → sim_local/v7_deploy/paper_est/export (486 v7-mount trials, Nov 3 – Dec 10; hook poses in base every 5th chunk sample ≈20 Hz, wrench corrected W and untared Wraw, est steps). Nov and Dec seats agree in the true eyelet frame (median ≈ −0.5, −0.5, −0.5 mm) despite the T_fh recalibration → one map.
- Replay: sunrise-wrapper-a0/experiments/offline_paper_est_v7.py (A0 hook_v6 config: λ_w 100 map_augment, sel 20, posterior refine 6, guess range 7.5/20/7.5, bounds_xi 5/10/5, z known), at the SMC replay's estimate steps, seeded from the prior belief every time. Map = exported trials at ~10 Hz in the true eyelet frame (all phases, contact + free), ~265k rows.
- LEAK found: leave-one-run-out map gave 100% right, 0.5 mm / 0.3° from the FIRST estimate (12 trials; kept as raw_loro_LEAKY). paper_edge uses 17 fixed offsets repeated in every run and the policy executes in the belief frame, so same-offset trials from other runs trace the same path in the true frame → path fingerprinting. Any v7 map from paper_edge runs must hold out same-offset trials.
- Rerun with --holdout corner (run + same 6-DoF offset) and quad (run + same translation offset, any rotation); arms raw / pose / corr. Outputs paper_est/<arm>_<holdout>/est.csv; compare with compare_smc_mip.py.
- RESULT (123 trials, 1098 estimates, same steps as the SMC replay; xy error in the true eyelet frame; end-of-observation estimate per trial, right ≤4 / mid / wrong ≥8 mm):
  SMC (raw estimate, live config)   75 / 7 / 18%   x med 1.4, y med 1.1 mm
  A0 raw wrench, corner hold-out    55 / 28 / 18%  x med 3.1, y med 1.1; rotation not recovered (MAE 4.6–5.1°, prior is 5°)
  A0 raw wrench, quad hold-out      26 / 37 / 37%
  A0 pose only, corner              29 / 28 / 43%
  A0 corrected wrench, corner       52 / 23 / 25%
  Clean subset (112) same ordering. Time 2.8 s (A0) vs 3.1 s (SMC) per estimate. corner → quad drop = residual path fingerprinting from neighbouring rotation corners, so the honest A0 figure is ≤ 55%.
  Crosstab (corner): SMC right & A0 wrong 13, SMC wrong & A0 right 12 → partly complementary, no dominance.
- Conclusion: with a v7 map from these runs the paper's estimator is worse than the SMC on v7 observations; swapping estimators would not fix the campaign. Caveats: map = 486 closed-loop policy/SMC trials, no dedicated randomized map collection (paper v1: 1080 trials); A0 config tuned on hook_v6, not retuned; observations come from the SMC's probing, not the paper's closed loop.
- Per-trial maps (9.9 GB) deleted after the run; regenerate with the driver (~4 s each).

## 2026-12-10 ~13:00 — SMC + A0 agreement gate (offline; paper_est/agree_gate.py, output agree_gate.txt)
End-of-observation belief, 123 trials (live: right 82 / mid 7 / wrong 11 / none 23; live P(assembled | class): right 0.80, mid 0.43, wrong 0.45, none 0.40):
- Hard veto (live AND |SMC−A0|xy ≤ d), A0 corner hold-out: d 4 → wrong 11 → 0 but right 82 → 48; projected assembled 83 → 69. d 6: right 65, wrong 2, 76. Quad hold-out (cleaner A0): right ≤ 41.
- Rescue (accept low-P estimates A0 confirms): +1–2 right, +1 wrong. Negligible.
- Lane veto (|Δy| > 8 mm only): wrong 11 → 6, right 82 → 75, projected 80 (corner) / 76 (quad) vs 83 live.
- Disagreement at the end of observation in 71/123 (corner) → too frequent to be a probe trigger. Case 3 loses its right belief in 4 runs (A0 systematically off there).
Conclusion: no agreement rule beats the live gate; A0 is too imprecise (x ~3 mm) to serve as a confirmer on v7. Not deployed.

## 2026-12-10 evening — eyelet moved; re-calibration; newton-paper sim stage
- ~19:57 calibration.disassemble refused: hook 10.6 mm below the seat, turned ~28° (19.3 > 10 off-path). User re-seated by hand and re-calibrated.
- Seat record 20:02 + probe (results/calibration/hook_v7/20261210_200217: 84/84 probes touched, 530 steps kept). Hand-placed seat vs the Dec-8 23:39 calibration: (−0.83, +0.61, −5.37) mm, rot (1.4, 4.3, −9.3)° → the eyelet moved/turned (likely in the stuck-hook event). Fit (seat xyz + mount xy): seat (−0.07, −0.40, −0.44) ± 0.07 mm, mount (−0.59, +0.37) ± 0.5 mm; first touches |s| median 0.41, p90 0.78, none clear > 1 mm. New SUCC 552.2 −257.2 201.95 −88.57 −1.76 −182.3, MOUNT −21.32 −18.91 112.24 0 180 0 (old SUCC 554.10 −267.87 205.63 −79.37 2.81 −180.77: 10.7 mm base y, 9.2° yaw). NOT yet applied to hardware_v7.sh / calibration.yaml (awaiting user).
- New launcher stage `hardware_v7.sh newton-paper` (campaign-paper's SMC protocol in Newton; backup hardware_v7.sh.bak_newtonpaper) + kuka_hook_newton --policy-envelope (backup .bak_env). gpu2 (cam) staged: newton_hook venv (warp-lang 1.18.0+cu12: driver 555), scripts, sim_modes; runner ~/jobs_scratch/newton_paper_gpu2.sh.
- gpu2 newton-paper, 17 corners (cases 0–16, old calibration, --fast): 16/17 assembled, final estimate ≤ 3 mm in 16; case 12 no accepted estimate → prior → envelope guard. Cases 4 and 7 (robot's repeat failures) assemble in sim → their robot failures come from hardware effects (force offset, eyelet motion, contact), not the protocol.
- 2026-12-10 ~23:50: new calibration APPLIED (user): config/calibration.yaml hook_v7 + hardware_v7.sh MOUNT -21.32 -18.91 112.24 0 180 0 / SUCC 552.20 -257.20 201.95 -88.57 -1.76 -182.30 (backup hardware_v7.sh.bak_cal20261210). gpu2 sim runner still has the old values.
- 2026-12-11 00:07 calibration.disassemble (user-requested, run by Claude, ROS2ClientV2 started by user): start 0.8 mm / 0.1° from path pose #235 (the new calibration fits the hand-placed seat), out along the reversed path in 60 poses, lag ≤ 2.6 mm, peak |F| ≤ 5.9 N, lifted 60 mm. Camera before/after (scratchpad hook_{before,after}_disassembly.jpg): eyelet upright after.

## 2026-12-11 — campaign-paper, SMC, new calibration (run 20261211_001356_paper_edge), first pass of the 17 corners
Calibration: 20261210_200217 fit (SUCC 552.20 -257.20 201.95 -88.57 -1.76 -182.30, MOUNT -21.32 -18.91). Live SMC unchanged.
| trial/case | est err (mm) | outcome |
|---|---|---|
| 0 | 6.5 (wrong lane accepted early) | envelope guard rz |
| 1 | 1.6 | skipped: table 7 mm |
| 2 | 0.7 | assembled |
| 3 | 2.6 | assembled |
| 4 | 2.8 | assembled |
| 5 | 3.3 | envelope guard rx (good belief) |
| 6 | 1.3 | assembled |
| 7 | 5.2 | skipped: table 8 mm |
| 8 | 15.8 (none accepted after 2 re-obs) | interrupted: controller ended FRI at 03:23 (link clean) |
| 9 | 1.6 | assembled |
| 10 | 13.6 (wrong accept, P 0.99 at step 6) | envelope guard x |
| 11 | 0.7 | assembled |
| 12 | – | skipped: start within table margin |
| 13 | 0.7 | assembled |
| 14 | 0.9 | assembled |
| 15 | 15.8 (none accepted) | envelope guard rz |
| 16 | 12.4 (estimate flipped late, fit 0.62) | envelope guard ry |
Tally: 8/12 completed assembled; 3 table skips; 1 FRI interruption. Failures: 4 of 5 estimator-side (wrong/none), 1 execution with good belief (t5).
Operational: start check (|p|<45 mm, z<35) false-positive "engaged" twice (t1/t2, t7/t8) when the hook is parked near the eyelet after a table-refused reset -> operator waits (01:10-03:19). Camera bumped twice (watcher can't re-reference; manual checks: eyelet unmoved through 07:32).

## 2026-12-11 08:30 — table collision avoidance for the reset (table_escape)
Cause of the table stops (trials 1, 7, 16, 23 + their operator waits): the arm's lowest point is LINK 6 (A6/A7 housing), with
A6 ~ 90-104 deg when the hook is pitched ~84-97 deg low by the eyelet (6-8 mm above the table; hook 25-60 mm, elbow > 50).
The elbow's whole self-motion gains < 1 mm there (ArmPlanner already at the best psi); turning the hook back about its own y
by 10 deg gains ~40 mm. Also: the reset and FRI checks counted the arm's CURRENT pose, so an arm already < limit could never
be moved off (every reset from there refused).
Added (opt-in, now on in campaign-paper*): kuka_hook_campaign --reset-table-mm 15 (exact check: every link at the
ArmPlanner joints the reset will run, path_low) --table-escape: on refusal, via poses (hook turned +-5..30 deg about its own
x/y/z, lifted 0-15 mm), smallest first, each via hook_disassembly_planner.plan_via (straight move CAD-checked, then the goal
field) and accepted if never lower than now on the way to the via pose and >= 15 mm after it; kuka_hook_fri._check_table
allows such a move (escape_from_below: never > 1 mm lower than the start). Offline on the recorded refusals (t1, t7, t16;
t23 by IK): all escaped with y -5 deg, 28-30 mm above the table, 0.9-9.6 mm clear of the CAD, joint steps <= 0.5 deg,
~1 s planning, 3-5 s motion. Backups: *.bak_tablevia, hardware_v7.sh.bak_tableescape.
Not addressed: the assembly-phase ratchet (table_limit's floor = min(margin, now) lets clearance creep 3-5 mm/step while the
policy keeps asking pitch +10) -> chunk refusals skip trials (t1, t7, t23).
