#!/bin/bash
# probe_job.sh COND SET CASES MODE   (one slice of the policy-analysis episodes)
COND=$1; SET=$2; CASES=$3; MODE=$4; [ "$MODE" = "-" ] && MODE=""
J=$HOME/jobs_scratch/probe_rl; OUT=$J/runs/${COND}_${CASES}
[ -f $OUT/summary.json ] && exit 0
mkdir -p $J/runs
PROBE_WRENCH=$MODE PROBE_SEED=${CASES%%-*} $J/probe_run.sh $OUT $SET $CASES > $J/runs/${COND}_${CASES}.log 2>&1
echo "$(date +%H:%M:%S) $COND $CASES exit $?" >> $J/progress.log
