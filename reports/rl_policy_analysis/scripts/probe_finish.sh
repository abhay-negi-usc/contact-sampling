#!/bin/bash
# on mm: stop the corner sims at 32 corners each, wait for the analysis episodes, then run the analysis
J=$HOME/jobs_scratch/probe_rl; cd $J
n_of() { grep -c '^{"case"' corners/$1.log 2>/dev/null || echo 0; }
kill_run() { for p in $(ps -eo pid,args | grep "[n]ewton_probe.py" | grep "corners/$1 " | awk '{print $1}'); do kill $p; done; }
until [ -f RUNS_DONE ] && [ $(n_of R0_old) -ge 32 ] && [ $(n_of R1_barrier_noenv) -ge 32 ]; do
  [ $(n_of R0_old) -ge 32 ] && kill_run R0_old
  [ $(n_of R1_barrier_noenv) -ge 32 ] && kill_run R1_barrier_noenv
  sleep 30
done
kill_run R0_old; kill_run R1_barrier_noenv
echo "$(date +%H:%M:%S) sims done; analysis starting" >> progress.log
OMP_NUM_THREADS=8 ~/miniconda3/envs/mujoco_env/bin/python probe_analysis.py --policy $HOME/jobs_scratch/v7deploy/policy_T15y_v7cell_it500.npz \
  --runs "protocol:$J/runs/protocol_*" "wide:$J/runs/wide_*" "zero:$J/runs/zero_*" "bias:$J/runs/bias_*" \
  --robot $J/robot/20261212_193149_policy_noest_paired_paper_40 $J/robot/20261212_201303_policy_noest_paper_simonly_80 \
  --probe-conds protocol wide --out $J/analysis > analysis.log 2>&1
echo "$(date +%H:%M:%S) analysis exit $?" >> progress.log
touch ANALYSIS_DONE
