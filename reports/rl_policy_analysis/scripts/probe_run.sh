#!/bin/bash
# probe_run.sh OUT SET CASES [extra kuka_hook_newton args]   (env PROBE_WRENCH, PROBE_SEED)
J=$HOME/jobs_scratch; OUT=$1; SET=$2; CASES=$3; shift 3
cd $J/contact-sampling/scripts
export HOOK_DEPLOY_DIR=$J/v7deploy OMP_NUM_THREADS=1 PYTHONPATH=
exec nice -n 5 $J/envs/newton_hook/bin/python $J/probe_rl/newton_probe.py run --policy $J/v7deploy/policy_T15y_v7cell_it500.npz \
  --flange-to-hook -20.41 -19.25 112.24 0 180 0 --success-flange 542.79 -254.47 200.83 -99.92 0.41 -179.77 \
  --eval-set $J/v7deploy/$SET.npz --cases "$CASES" --error-scale 1 --impedance HOOK_LOW \
  --force-limit 60 --torque-limit 6 --table-mm 33 --table-margin 30 --max-steps 300 --trial-s 300 \
  --live-view off --fast --policy-envelope $J/v7deploy/policy_envelope.json --out-dir "$OUT" "$@"
