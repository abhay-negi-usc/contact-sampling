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
