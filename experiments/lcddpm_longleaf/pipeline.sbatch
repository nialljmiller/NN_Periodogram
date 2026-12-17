#!/bin/bash
#SBATCH -p rtx6k_gpu
#SBATCH --qos=gpu_rtx6k
#SBATCH -c 16
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH -o /hickory/users/n/i/nillmill/nnp/logs/%x_%j.out
# One arm, one seed: train -> ranker -> val eval in a single allocation (Slurm job completion is unreliable
# on this cluster, so no --dependency chains). Stage scripts are read only when their stage starts.
#   sbatch -J nnp-base-s1 -w cyclops-00X pipeline.sbatch RUNDIR SEED DATA REAL_LIST
set -uo pipefail
source /hickory/users/n/i/nillmill/nnp/exp/common.sh
RUN=$1; SEED=$2; DATA=$3; REAL_LIST=$4; RDATA=${5:-$SHARDS}   # RDATA: shards for the ranker training stars
cd /hickory/users/n/i/nillmill/nnp
echo "job $SLURM_JOB_ID on $(hostname) $(date)  run=$RUN seed=$SEED data=$DATA real=$REAL_LIST ranker_data=$RDATA"
gpu_check || { echo "abort: GPU in use"; exit 3; }
test -e "$RUN" && { echo "abort: $RUN exists (never reuse run directories)"; exit 4; }
mkdir -p "$RUN"; cp "$REAL_LIST" "$RUN/real_list.txt"; cp -r "$EXP" "$RUN/exp_snapshot"
start_monitor "$RUN/monitor.log"
for stage in train ranker eval; do
    echo "=== stage $stage start $(date +%F_%T)"
    case $stage in
        train)  bash "$EXP/stage_train.sh" "$RUN" "$SEED" "$DATA" "$REAL_LIST" 8 ;;
        ranker) bash "$EXP/stage_ranker.sh" "$RUN" "$RDATA" ;;
        eval)   bash "$EXP/stage_eval.sh" "$RUN" 8 ;;
    esac
    rc=$?
    echo "=== stage $stage exit $rc $(date +%F_%T)"
    [ $rc -eq 0 ] || { kill $MONITOR_PID 2>/dev/null; echo "chain stopped"; exit $rc; }
done
kill $MONITOR_PID 2>/dev/null
echo "all done $(date +%F_%T)"
