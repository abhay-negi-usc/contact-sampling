#!/bin/bash
# The RL policy AS IS, no estimator in the loop (implicit pose estimation), for a paired comparison with the paper pipeline
# (explicit estimation), 2026-12-12. The policy acts in the initial, offset belief for the whole trial: it sees the hook pose
# in the believed eyelet frame, the hook wrench and its last action (its trained observations); nothing updates the belief.
#
#   ./policy_noest_v7.sh [EVAL_SET_PREFIX] [extra kuka_hook_campaign.py args]
#     EVAL_SET_PREFIX  default paired_paper_40 (make_paired_eval_set.py): the SAME offsets / start the paper pipeline replays
#                      (experiment.failure_replay with PREFIX.csv); cases 0..N-1 in order
#   Env: FAKE=1 (rehearse offline: fake FRI), POLICY (default: hardware_v7.sh's), GCORR=0 (no hook-wrench gravity correction),
#        MATCH=0 (no ModelMatch), TRIAL_S (default 300 = the paper's trial_time_limit), MAX_STEPS (default 300 = training)
#
# Pendant: LBRServer (FRI: client IP 192.168.10.150, port 30200, POSITION client command mode, CARTESIAN_IMPEDANCE control).
# For a fair comparison set LBRServer's Cartesian stiffness to the paper's HOOK_LOW (1000 N/m, 25 N m/rad) and pass it here:
#   --kuka-stiffness 1000 1000 1000 25 25 25   (otherwise the FRI driver assumes the app's 2000 / 200).
# Same as the paper protocol: offsets (uniform x+-5 y+-15 z0 mm, ABC +-5 deg), start (the nominal path at 0.1 in the
# belief), time limit (300 s), calibration (hardware_v7.sh MOUNT / SUCC). Score both with compare_explicit_implicit.py.
set -e
D=/home/rp/abhay_ws/sim_local/v7_deploy/deploy
HW=$D/hardware_v7.sh
# the calibration and the policy come from hardware_v7.sh (one source of truth)
eval "$(grep -E '^(HZ|MOUNT|SUCC)=' "$HW")"
eval "$(grep -E '^POLICY=' "$HW" | sed "s|\$D|$D|g")"
FPY=/home/rp/abhay_ws/sim_local/v7_deploy/envs/hook_fri/bin/python
PREFIX=${1:-paired_paper_40}; [ $# -gt 0 ] && shift
SET=$D/$PREFIX.npz
[ -f "$SET" ] || { echo "no eval set $SET (make_paired_eval_set.py --out $PREFIX)"; exit 1; }
N=$("$FPY" -c "import numpy as np; print(len(np.load('$SET', allow_pickle=True)['err']))")
STAMP=$(date +%Y%m%d_%H%M%S)
OUTD="$D/campaign_v7/${FAKE:+fake_}${STAMP}_policy_noest_$PREFIX"
CA=""; [ -n "$FAKE" ] && CA="--fake-fri --yes --live-view off"   # a rehearsal must not stream to the live viewer (it shows the real run)
MM=""; [ "${MATCH:-1}" = 1 ] && MM="--model-match"
GC="--wrench-gcorr ${GCORR_FILE:-$D/hook_v7_gcorr_20261209.json}"; [ "${GCORR:-1}" = 0 ] && GC=""
echo "policy (no estimator): $(basename "$POLICY") | eval set $PREFIX ($N cases, error scale 1) | mount $MOUNT | success $SUCC"
echo "out: $OUTD"
cd /home/rp/abhay_ws/contact-sampling
exec "$FPY" scripts/kuka_hook_campaign.py --policy "$POLICY" --flange-to-hook $MOUNT --success-flange $SUCC \
    --eval-set "$SET" --cases 0-$((N - 1)) --error-scale 1 --max-steps "${MAX_STEPS:-300}" --trial-s "${TRIAL_S:-300}" \
    --arm-plan --yes \
    --force-limit 60 --torque-limit 6 --tare-max 25 10 --table-mm 33 --table-margin 30 --collision-mm 10 \
    --approach-mm-s 100 --policy-envelope "$D/policy_envelope.json" \
    --reset-planner goalfield --reset-table-mm 15 --table-escape \
    $GC $MM $CA --out-dir "$OUTD" "$@"
