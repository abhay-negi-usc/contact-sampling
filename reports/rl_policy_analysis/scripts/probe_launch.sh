#!/bin/bash
# all policy-analysis episodes on mm, P parallel Newton processes
J=$HOME/jobs_scratch/probe_rl; P=${1:-5}
xargs -P $P -L 1 $J/probe_job.sh < $J/probe_jobs.txt
touch $J/RUNS_DONE
