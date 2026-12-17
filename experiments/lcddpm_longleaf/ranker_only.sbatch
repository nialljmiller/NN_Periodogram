#!/bin/bash
# Experiment B: keep a finished run's network (best.pt), retrain only the ranker on RDATA (which may hold a
# synthetic shard), then the usual validation scoring and the large Gaia-confirmed scoring.
#   sbatch -J nnp-B-NAME ranker_only.sbatch NEWRUN SRCRUN RDATA
#SBATCH -p rtx6k_gpu
#SBATCH --qos=gpu_rtx6k
#SBATCH --gres=gpu:1
#SBATCH -c 32
#SBATCH --mem=96G
#SBATCH -t 24:00:00
#SBATCH -o /hickory/users/n/i/nillmill/nnp/logs/%x_%j.out
set -uo pipefail
source /hickory/users/n/i/nillmill/nnp/exp/common.sh
RUN=$1; SRC=$2; RDATA=$3; BIG=/hickory/users/n/i/nillmill/nnp/bench/val_gaia_all.npz
test -e "$RUN" && { echo "abort: $RUN exists"; exit 4; }
mkdir -p "$RUN"; cp "$SRC/best.pt" "$SRC/config.json" "$RUN/"; echo "network from $SRC; ranker data $RDATA" > "$RUN/ORIGIN.txt"
cp -r "$EXP" "$RUN/exp_snapshot"
for stage in ranker eval big; do
  echo "=== stage $stage start $(date +%F_%T)"
  case $stage in
    ranker) bash "$EXP/stage_ranker.sh" "$RUN" "$RDATA" ;;
    eval)   bash "$EXP/stage_eval.sh" "$RUN" 16 ;;
    big)    (cd $CODE/training && $PY -u error_analysis.py --sample $BIG --out $RUN/big_tta4_ranker.json --weights $RUN/best.pt --tta 4 --ranker $RUN/ranker.pt --procs 32) ;;
  esac
  rc=$?; echo "=== stage $stage exit $rc $(date +%F_%T)"
  [ $rc -eq 0 ] || { echo "chain stopped"; exit $rc; }
done
echo "all done $(date +%F_%T)"
