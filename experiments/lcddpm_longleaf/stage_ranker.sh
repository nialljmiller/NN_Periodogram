#!/bin/bash
# Stage (b): candidate ranker for this run's network, exactly as the released ranker (ranker_v4_big):
# shortlists of up to 10,000 train-split stars per labelled shard (vvv_real skipped by ranker_data.py),
# seed 1; validation shortlists from the val sample (only printed; the epoch is chosen on a train holdout).
#   bash stage_ranker.sh RUNDIR [RANKER_DATA]
# RANKER_DATA defaults to the real shards for both arms, so the ranker's training stars are identical.
set -euo pipefail
source /hickory/users/n/i/nillmill/nnp/exp/common.sh
RUN=$1; RDATA=${2:-$SHARDS}
cd "$CODE/training"
test -s "$RUN/best.pt"
$PY -u ranker_data.py --data "$RDATA" --split train --per-shard 10000 --seed 1 --device cuda \
    --weights "$RUN/best.pt" --out "$RUN/ranker_train.npz"
$PY -u ranker_data.py --sample "$SAMPLE" --device cuda --weights "$RUN/best.pt" --out "$RUN/ranker_val.npz"
$PY -u train_ranker.py --train "$RUN/ranker_train.npz" --val "$RUN/ranker_val.npz" --out "$RUN/ranker.pt" --epochs 40
