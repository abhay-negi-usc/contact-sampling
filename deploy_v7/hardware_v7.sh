#!/bin/bash
# The hook policy on the iiwa 14, 2026-10-29 mount. One stage per run. Extra flags pass through.
# The policy stages and the campaign drive the arm over FRI (LBRServer on the smartPAD: client IP 192.168.10.150, port
# 30200, POSITION client command mode, CARTESIAN_IMPEDANCE control mode; scripts/kuka_hook_fri.py); BACKEND=sunrise
# runs them over ROS2ClientV2 instead. probe-in / probe-out / guide set Sunrise's impedance themselves: ROS2ClientV2.
#   ./hardware_v7.sh check            connect and report, no motion
#   ./hardware_v7.sh diag             commanded vs measured pose at each impedance (BACKEND=sunrise only)
#   ./hardware_v7.sh setup            axes test in free space (CAL=1: also the load-model calibration), then stops
#   ./hardware_v7.sh exact --step     the eval cases with the belief exact (sim: 40/40 declared + pull test)
#   ./hardware_v7.sh half             the same cases, belief errors x0.5 (up to +-10 mm / deg; sim: 39/40)
#   ./hardware_v7.sh full             the same cases, belief errors x1 (up to +-20)
#   ./hardware_v7.sh campaign         100 trials in a row (eval cases 0-99; --cases, --error-scale), the hook taken out
#                                     of the eyelet between trials, data and metrics per trial (kuka_hook_campaign.py)
#   ./hardware_v7.sh campaign-unc     the same, the target pose uncertain: belief errors x0.25 (up to +-5 mm and +-5 deg
#                                     per axis); out dir campaign_v7/STAMP_unc5. Both campaigns refuse any path that
#                                     would bring the arm within 10 mm of the table and skip that trial (--collision-mm)
#   ./hardware_v7.sh campaign-smc     campaign-unc's trials with closed-loop estimation (kuka_hook_smc.py): noisy
#                                     policy steps until it would declare (<= 80), an SMC estimate of the eyelet's
#                                     position from their contacts (prior +-5; the rotation stays the belief's:
#                                     --est-axes 6dof for all six), the path retraced to the start, then the policy
#                                     re-estimating from all contacts every 10 steps, until it declares or 300 steps
#                                     (the whole trial) run out; out dir campaign_v7/STAMP_smc5. The view draws the
#                                     estimated eyelet (green) beside the real one (blue)
#   ./hardware_v7.sh campaign-y15     the policy alone, the eyelet off by exactly +15 mm (even cases) or -15 mm (odd)
#                                     in its y only (~ the robot base's -x), the rest exact: eval_set_y15_500.npz, the
#                                     same start poses; out dir campaign_v7/STAMP_y15
#   ./hardware_v7.sh campaign-smc-y15 the same cases: first an OPEN-LOOP observation collection, no policy, as
#                                     sunrise-wrapper collects for the hook (complex_assembly_motion, hook_v6): the
#                                     reference path run in chunks of 60% in the latest estimate, with smooth random
#                                     offsets (SD 3/15/6 mm, 3/3/3 deg, gone by 60% of the path), re-estimating in the
#                                     background as it goes (the next estimate starts once the last is in and 5 new
#                                     contact samples have come); then the path retraced and the POLICY assembles in
#                                     the estimate, still re-estimating, until it declares or 300 steps. Prior +-20 mm
#                                     in y (the truth at +-15 inside the box), 4 in x and z, centred at x -1 mm (the
#                                     calibration bias the 2026-11-04 run's estimates showed), 2 deg. Since 2026-11-05:
#                                     free-space samples (< 1.5 N) in the likelihood, a belief update only at P(correct)
#                                     >= 0.9, the observation ended once 3 estimates agree (2 mm, P >= 0.95, >= 60
#                                     contacts), the retrace shortened (kuka_hook_smc.py). Live plot of the estimates, the same file every run (keep it
#                                     open): hook_rl/deploy/live_estimate.png; each trial's in RUN/estimates/
#   ./hardware_v7.sh campaign-xyz20   the policy alone, the eyelet at a corner of +-[5, 5, 20] mm in x, y, z (rotations
#                                     exact): eval_set_xyz5x5x20_500.npz, the same start poses, all 8 corners once per
#                                     8 cases (shuffled); a start within 3 mm of the real eyelet is skipped (cases 60,
#                                     69 of 0-99: z +20 lowers it onto the loop); out dir STAMP_xyz20
#   ./hardware_v7.sh campaign-smc-xyz20  the same cases with campaign-smc-y15's open-loop collection and estimates,
#                                     prior +-[10, 10, 25] mm (the corners inside the box); out dir STAMP_smc_xyz20
#                                     The y15 and xyz20 stages: a 180 s limit per trial (--trial-s, all phases), and the arm
#                                     planned (--arm-plan): the elbow is turned in place above each
#                                     start to the arm angle with most wrist / joint margin over the path ahead, then
#                                     steered along every chunk (8 / 9 y15 trials flipped the wrist without it)
#   ./hardware_v7.sh campaign-paper   UNATTENDED, open-ended: the paper's hook protocol, every offset AT THE EDGE of its
#                                     bound (x+-5 y+-15 mm, rotations +-5 deg; the 32 corners, each once per 32 trials:
#                                     eval_set_paper_edge_10016.npz); campaign-paper-uniform: uniform within those bounds
#                                     (eval_set_paper_uniform_10000.npz). Both: the CAD SMC
#                                     estimator; the reset planned on the CAD (hook_disassembly_planner, goal field);
#                                     a force over 60 N or torque over 6 N m backs off 3 mm, holds and waits for
#                                     Enter (take it out, go on) / s / q. q + Enter any time stops after the trial.
#                                     Speed (2026-12-09): approach lines at 100 mm/s. (--no-retrace was tried and
#                                     dropped: the exploration ends at the seat, where the policy declares at once,
#                                     so it never assembled -- 0 policy steps in 11 robot trials.) Exploration: the random smooth noise (as before;
#                                     --obs-sweep-y 18 sweeps y deterministically instead); no accepted estimate ->
#                                     back to the start and observe again (<= 2 times); trials up to 300 s. After
#                                     the retrace, re-approach the start pose in the estimated belief; a policy step
#                                     leaving its sim training envelope (policy_envelope.json) is undone (<= 3).
#                                     EST=ens: the sim-trained set-transformer ensemble (hook_ens/neural_fix, x y only)
#                                     in place of the CAD SMC, same protocol
#   ./hardware_v7.sh probe-in         calibration probes from inside the loop (hook seated by hand first)
#   ./hardware_v7.sh probe-out        calibration probes from above the loop (hook out and clear first)
#   ./hardware_v7.sh fit P1.npz P2.npz   fit mount + success pose to the probes (kuka_hook_calib_fit.py)
#   ./hardware_v7.sh guide            hand-guide the arm: soft hold, the set point follows the hand (Enter records)
#   ./hardware_v7.sh view             Newton viewer, live from any stage above or `newton` (another terminal)
#   ./hardware_v7.sh replay RUN_DIR   Newton viewer replaying a run's episodes, robot or Newton (--episode N)
#   ./hardware_v7.sh newton           the policy on the Newton cell (CAD contact), real time (--fast: ~3x), CASES
#   ./hardware_v7.sh newton-paper     campaign-paper's protocol in the Newton cell (sim, no robot): paper_edge offsets,
#                                     the CAD SMC with the robot's settings (gate 0.8, box 10/22/6, caps 150/200/1024,
#                                     6 N contact labels, sigma 1, fit/free-pen checks, 2 re-observations, policy envelope,
#                                     reapproach, 400 s); CASES (0-16 = the 17 corners), --fast for ~3x; watch with `view`
# Env: POLICY (default policy_T15y_v7cell_it500), CASES (default 0-9), OUT, FAKE=1 (rehearse offline), PLAN=1
# (--arm-plan in any campaign stage: the elbow reset above each start and steered along every chunk),
# BACKEND (fri | sunrise), WM (a wrench_model.json to load; only for policies that use the wrench), MATCH=0 (no ModelMatch).
# HOOK_LOW (Sunrise; over FRI the stiffness is LBRServer's): with the BNC load data right (0.193 kg) the robot still
# holds a ~4 N sideways force at rest that its model does not explain (diag: 20 mm at LOW, 4 mm at HOOK_LOW). Contact
# at HOOK_LOW peaks at 24 N in sim; force limit 250 N (was 30). Tare limit 25 N, 10 N m (was 6, 1.0; over FRI
# the arm reads up to ~1 N m at rest). The eyelet stands 10 mm deep in a table at base z 33 mm, which the policy's
# scoop (hook pitched to ~120 deg) would drive the A6 housing ~10 cm into; each step's action loses the part that
# would bring the arm within 30 mm of it (--table-mode project; sim: no loss of success, nearest 19 mm).
set -e
cd /home/rp/abhay_ws/contact-sampling
# LOCAL COPY (2026-12-08): the external drive has unreadable sectors; everything this script reads and writes is here.
D=/home/rp/abhay_ws/sim_local/v7_deploy/deploy
export HOOK_DEPLOY_DIR=$D   # kuka_hook_deploy.BULK (arm points, default outputs, live plot)
OUT=${OUT:-$D/robot_v7}
PY=/home/rp/miniconda3/envs/sunrise_wrapper/bin/python      # ROS2ClientV2 (kuka_sunrise)
FPY=/home/rp/abhay_ws/sim_local/v7_deploy/envs/hook_fri/bin/python   # FRI: pyFRI 1.2.1 (FRI client 1.15), ruckig, numpy < 2 (pyFRI misreads arrays under 2)
NPY=/home/rp/abhay_ws/sim_local/envs/newton_hook/bin/python  # Newton 1.7 + MuJoCo 3.15: local copy (2026-12-08) of the drive's newton_hook overlay on envs/newton
POLICY=${POLICY:-$D/policy_T15y_v7cell_it500.npz}   # 2026-12-09: the paper campaigns' policy (was policy_T20z_k)
CASES=${CASES:-0-9}
BACKEND=${BACKEND:-fri}
# Calibrated 2026-11-02 from contact probes (probe/threaded_20261102_182844, HIGH; poses up to first touch): the crook
# is 31.3 +- 0.4 mm from the flange axis on the 45-deg diagonal, not 50 (the 2026-10-30 run: 29.3 +- 0.5), and the
# hook sat (-1.8, +1.0, -0.7) mm off the eyelet frame when the success pose was taught. Before: R=-35.35533906 (50 mm)
# and SUCC="547.12 -257.88 207.06 -94.03 1.24 -179.90" (the taught flange pose).
# 2026-12-08: re-calibrated to the simulation's success pose (sunrise-wrapper-abhay calibration/: hand-placed seat,
# 84 probes, fit results/calibration/hook_v7/20261208_143606/fit.json: seat (-1.94, +0.92, -0.42) mm, crook
# (-21.63, -19.60) mm = 29.2 mm from the flange axis; first touches |s| median 0.35 mm). The eyelet frame moved
# (-1.1, +2.6, -0.3) mm and ~2 deg from 11-02's. 11-02 values: MOUNT="-22.13 -22.13 112.24 0 180 0",
# SUCC="546.04 -259.61 206.34 -94.03 1.24 -179.90".
R=-21.32    # (x; y is -18.91: MOUNT below is written out, not "$R $R")
# the hook origin is the inside of the crook: 117.5 mm (measured to its outside) - the 5.26 mm wire under it
HZ=112.24
# 2026-12-08 23:39 re-calibration (results/calibration/hook_v7/20261208_233054) after the 154 N POSITION-control
# contact; 14:36 values were MOUNT="-21.63 -19.60 $HZ 0 180 0", SUCC="543.54 -263.31 204.87 -95.19 3.13 -179.08".
# 2026-12-10 20:02 re-calibration (results/calibration/hook_v7/20261210_200217; the eyelet moved: hook found stuck
# 10.6 mm low / 28 deg turned). 23:39 values: MOUNT="-20.73 -19.28 $HZ 0 180 0", SUCC="554.10 -267.87 205.63 -79.37 2.81 -180.77".
MOUNT="-20.41 -19.25 $HZ 0 180 0"   # 2026-12-12 14:34 calibration, 2x probes (was -20.50 -19.39)
SUCC="542.79 -254.47 200.83 -99.92 0.41 -179.77"   # 2026-12-12 14:34, 2x probes; eyelet turned ~17 deg (was 554.38 -260.40 201.27 -83.36 0.47 -181.87)
ARGS="robot $POLICY --flange-to-hook $MOUNT --success-flange $SUCC
      --impedance HOOK_LOW --force-limit 250 --torque-limit 30 --tare-max 25 10 --table-mm 33 --table-margin 30
      --eval-set $D/../bench_nominal/eval_set_T20z_500.npz --backend $BACKEND"
if [ "$BACKEND" = sunrise ]; then
  RPY=$PY
  [ -n "$FAKE" ] && ARGS="$ARGS --fake-sunrise --port 30118 --yes"
else
  RPY=$FPY
  [ -n "$FAKE" ] && ARGS="$ARGS --fake-fri --yes"
fi
[ -n "$WM" ] && ARGS="$ARGS --wrench-model $WM"
# ModelMatch (kuka_hook_deploy): under LBRServer the arm settles 3-5 mm off its targets in free space, and the policy,
# planning each step from the measured pose, then drifts by that every step (Newton with such an offset: 0/30; with
# the correction 30/30, and 30/30 without the offset). MATCH=0 runs without it.
MM=""
[ "${MATCH:-1}" = 1 ] && MM="--model-match"
ARGS="$ARGS $MM"
CALIB=""
[ -n "$CAL" ] && CALIB="--calibrate"
STAMP=$(date +%Y%m%d_%H%M%S)
stage=${1:-}
[ $# -gt 0 ] && shift
# FRI host check (2026-11-06; warnings only, nothing is changed). The smartPAD's "Wrong FRI session state Monitoring
# (Wait) in active phase of FRI motion" means the controller rated the link below GOOD: this PC's replies came late or
# were lost. The driver asks for real-time priority 80 (SCHED_FIFO) and gets none while the rtprio limit is 0; the
# onboard port enp4s0 (already 192.168.10.150/24) is steadier than the USB adapter. The run logs [link] lines.
fri_host_check() {
  local rt gov dev
  rt=$(ulimit -r)
  gov=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null || true)
  dev=$(ip route get 192.168.10.122 2>/dev/null | sed -n 's/.* dev \([^ ]*\).*/\1/p' || true)
  if [ "$rt" = 0 ]; then
    echo "FRI host: the FRI driver will get no real-time priority (rtprio limit 0). In this terminal: sudo prlimit --pid \$\$ --rtprio=95"
  fi
  if [ -n "$gov" ] && [ "$gov" != performance ]; then
    echo "FRI host: CPU governor '$gov'. For steadier timing: sudo cpupower frequency-set -g performance"
  fi
  case "$dev" in enx*) echo "FRI host: the robot link runs through the USB adapter $dev; the onboard port enp4s0 (same address) is steadier" ;; esac
  return 0
}
case $stage in
  check|diag|setup|exact|half|full|campaign*) if [ "$BACKEND" = fri ] && [ -z "$FAKE" ]; then fri_host_check; fi ;;
esac
case $stage in
  check) $RPY scripts/kuka_hook_deploy.py $ARGS --check-only --out-dir "$OUT/check_$STAMP" "$@" ;;
  diag)  $RPY scripts/kuka_hook_deploy.py $ARGS --cases 0 --error-scale 0 --diag-offset --out-dir "$OUT/diag_$STAMP" "$@" ;;
  setup) $RPY scripts/kuka_hook_deploy.py $ARGS --cases 0 --error-scale 0 $CALIB --axes-test --setup-only \
             --out-dir "$OUT/setup_$STAMP" "$@" ;;
  exact) $RPY scripts/kuka_hook_deploy.py $ARGS --cases "$CASES" --error-scale 0 --out-dir "$OUT/exact_$STAMP" "$@" ;;
  half)  $RPY scripts/kuka_hook_deploy.py $ARGS --cases "$CASES" --error-scale 0.5 --out-dir "$OUT/half_$STAMP" "$@" ;;
  full)  $RPY scripts/kuka_hook_deploy.py $ARGS --cases "$CASES" --error-scale 1 --out-dir "$OUT/full_$STAMP" "$@" ;;
  campaign|campaign-unc|campaign-smc|campaign-y15|campaign-smc-y15|campaign-xyz20|campaign-smc-xyz20|campaign-paper|campaign-paper-uniform)
             CA=""; [ -n "$FAKE" ] && CA="--fake-fri --yes"
             EA=""; TAG=""; [ "$stage" = campaign-unc ] && EA="--error-scale 0.25" && TAG="_unc5"
             [ "$stage" = campaign-smc ] && EA="--error-scale 0.25 --estimator smc --max-steps 300" && TAG="_smc5"
             Y15="--eval-set $D/eval_set_y15_500.npz --error-scale 1 --arm-plan --trial-s 180"
             XYZ20="--eval-set $D/eval_set_xyz5x5x20_500.npz --error-scale 1 --arm-plan --trial-s 180"
             # exploration noise = sunrise-wrapper hook_v6 (paper): SD 3/15/6 mm 3/3/3 deg, zero from progress 0.6 and
             # at 300 s of wall clock (2 x its 150 s trial limit); NOISE="..." overrides
             NOISE=${NOISE:---explore-traj-std 3 15 6 3 3 3 --explore-traj-decay 0.6 --explore-traj-time-s 300}
             SMC="--estimator smc --max-steps 300 --explore-mode reference --est-every 1 --est-new-contacts 5 --est-min-contacts 10 --est-gate 0.8 --est-center -1 0 0 $NOISE"  # 2026-12-09: P gate 0.9 -> 0.8 (user)
             [ -n "$PLAN" ] && EA="$EA --arm-plan"
             [ "$stage" = campaign-y15 ] && EA="$Y15" && TAG="_y15"
             [ "$stage" = campaign-smc-y15 ] && EA="$Y15 $SMC --est-bound 4 20 4 2 2 2" && TAG="_smc_y15"
             [ "$stage" = campaign-xyz20 ] && EA="$XYZ20" && TAG="_xyz20"
             [ "$stage" = campaign-smc-xyz20 ] && EA="$XYZ20 $SMC --est-bound 10 10 25 2 2 2" && TAG="_smc_xyz20"
             # 2026-12-09: unattended, open-ended; the paper's hook offsets (uniform x+-5 y+-15 z0 mm, rotations
             # +-5 deg), the CAD SMC estimator (prior box around them, centred on the fresh calibration), the
             # goal-field reset; the wrench limit (60 N / 6 N m) backs off 3 mm and pauses for the operator
             PAPER="--eval-set $D/eval_set_paper_edge_10016.npz --cases 0-10015 --error-scale 1 --arm-plan --trial-s 180 --yes"
             PAPERU="--eval-set $D/eval_set_paper_uniform_10000.npz --cases 0-9999 --error-scale 1 --arm-plan --trial-s 180 --yes"
             # 2026-12-09: gravity correction of the hook wrench (fit_hook_gcorr.py on the Dec-9 runs; GCORR=0: off)
             GC="--wrench-gcorr ${GCORR_FILE:-$D/hook_v7_gcorr_20261209.json}"; [ "${GCORR:-1}" = 0 ] && GC=""
             SMCP="${SMC/--est-center -1 0 0/--est-center 0 0 0}"
             SMCP="${SMCP/--estimator smc/--estimator ${EST:-smc}}"   # EST=ens: the sim-trained ensemble
             # 2026-12-11: --reset-table-mm 15 --table-escape: the reset's table check exact, and a refused reset re-planned
             # through a via pose (the hook turned back / lifted) instead of asking the operator (kuka_hook_campaign.table_escape)
             [ "$stage" = campaign-paper ] && EA="$PAPER $SMCP --est-bound 10 22 6 5 5 5 --reset-planner goalfield --reset-table-mm 15 --table-escape" && TAG="_paper_edge"
             [ "$stage" = campaign-paper-uniform ] && EA="$PAPERU $SMCP --est-bound 10 22 6 5 5 5 --reset-planner goalfield --reset-table-mm 15 --table-escape" && TAG="_paper_uniform"
             # 2026-12-10 (user): paper campaigns cap the estimator: <= 150 contacts, <= 200 free-space samples, 1024 particles
             $FPY scripts/kuka_hook_campaign.py --policy $POLICY --flange-to-hook $MOUNT --success-flange $SUCC \
                 --force-limit 250 --torque-limit 30 --tare-max 25 10 --table-mm 33 --table-margin 30 \
                 --collision-mm 10 --out-dir "$D/campaign_v7/${FAKE:+fake_}$STAMP$TAG" $EA $MM $CA \
                 $( case $stage in campaign-paper*) echo "--force-limit 60 --torque-limit 6 --approach-mm-s 100 --obs-retries 2 --trial-s 400 --est-max-samples 150 --est-free-max 200 --est-particles 1024 --est-fit-min 0.75 --est-free-pen-max 10 --policy-envelope $D/policy_envelope.json --reapproach $GC" ;; esac ) "$@" ;;
  probe-in)  PA=""; [ -n "$FAKE" ] && PA="--fake --port 30119 --yes"
             $PY scripts/kuka_hook_probe.py --set threaded --flange-to-hook $MOUNT --success-flange $SUCC $PA \
                 --out-dir "$D/../probe/threaded_$STAMP" "$@" ;;
  probe-out) PA=""; [ -n "$FAKE" ] && PA="--fake --port 30119 --yes"
             $PY scripts/kuka_hook_probe.py --set outside --cases 0-5 --flange-to-hook $MOUNT --success-flange $SUCC \
                 $PA --out-dir "$D/../probe/outside_$STAMP" "$@" ;;
  fit)       cd scripts && conda run --no-capture-output -n mujoco_env python kuka_hook_calib_fit.py "$@" ;;
  guide)     GA=""; [ -n "$FAKE" ] && GA="--fake --port 30120 --yes"
             $PY scripts/kuka_hand_guide.py --flange-to-hook $MOUNT --success-flange $SUCC --table-mm 33 \
                 --table-margin 30 $GA "$@" ;;
  view)      $NPY scripts/kuka_hook_newton_view.py --flange-to-hook $MOUNT --success-flange $SUCC --table-mm 33 "$@" ;;
  replay)    RUN=$1; shift
             $NPY scripts/kuka_hook_newton_view.py --replay "$RUN" --table-mm 33 "$@" ;;
  newton)    cd scripts && $NPY kuka_hook_newton.py run --policy $POLICY --flange-to-hook $MOUNT --success-flange $SUCC \
                 --cases "$CASES" --impedance HOOK_LOW --force-limit 250 --torque-limit 30 --table-mm 33 --table-margin 30 \
                 --out-dir "$D/newton_v7/run_$STAMP" "$@" ;;
  newton-paper)  # 2026-12-10: the robot's campaign-paper SMC protocol in sim. Not modelled: the robot's force offset
             # (sim wrench is clean, so no gravity correction), the operator pause at 60 N (guard at 250 N / 30 N m as
             # `newton`), KUKA's 2000 N/m FRI stiffness (HOOK_LOW 1000 N/m), the between-trial goal-field reset.
             NOISE=${NOISE:---explore-traj-std 3 15 6 3 3 3 --explore-traj-decay 0.6 --explore-traj-time-s 300}
             cd scripts && $NPY kuka_hook_newton.py run --policy $POLICY --flange-to-hook $MOUNT --success-flange $SUCC \
                 --eval-set $D/eval_set_paper_edge_10016.npz --cases "$CASES" --error-scale 1 --arm-plan plan \
                 --impedance HOOK_LOW --force-limit 250 --torque-limit 30 --table-mm 33 --table-margin 30 \
                 --estimator smc --max-steps 300 --explore-mode reference --est-every 1 --est-new-contacts 5 \
                 --est-min-contacts 10 --est-gate 0.8 --est-center 0 0 0 --est-bound 10 22 6 5 5 5 $NOISE \
                 --obs-retries 2 --trial-s 400 --reapproach --est-max-samples 150 --est-free-max 200 \
                 --est-particles 1024 --est-fit-min 0.75 --est-free-pen-max 10 --est-contact-n 6 --est-sigma 1.0 \
                 --policy-envelope $D/policy_envelope.json --out-dir "$D/newton_v7/paper_$STAMP" "$@" ;;
  *) sed -n '2,69p' "$0" | sed 's/^# \{0,1\}//'; exit 1 ;;
esac
