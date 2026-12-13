#!/bin/bash
# 2026-10-29 hardware mount: hook at [-50/sqrt2, -50/sqrt2, 117.5] mm, ABC [0, 180, 0] on the flange; success
# flange pose [547.12, -257.88, 207.06] mm, [-94.03, 1.24, -179.90] deg. $1 = run name, $2 = policy npz, rest = flags.
cd /home/rp/abhay_ws/contact-sampling
B=/media/rp/Elements1/abhay_ws/contact-sampling/hook_rl; D=$B/deploy
R=$(python3 -c "print(-50/2**0.5)")
nice conda run --no-capture-output -n mujoco_env python scripts/kuka_hook_deploy.py sim $D/$2 \
  --eval-set $B/bench_nominal/eval_set_T20z_500.npz --cases 0-99 --cell hook_v6 --start-seed continuation \
  --flange-to-hook $R $R 117.5 0 180 0 --success-flange 547.12 -257.88 207.06 -94.03 1.24 -179.90 \
  --out-dir $D/$1 "${@:3}"
