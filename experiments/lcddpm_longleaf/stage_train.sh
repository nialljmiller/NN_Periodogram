#!/bin/bash
# Stage (a): PeriodsNet with the periods-v4 recipe.
#   bash stage_train.sh RUNDIR SEED DATA REAL_LIST [WORKERS]
# DATA: shard directory (baseline: $SHARDS; synthetic arm: a directory of symlinks to $SHARDS plus the synthetic shard)
# SYNTH, SYNTH_FRAC (environment, optional): generated-light-curve shard in DATA and its share of the injected examples
# REAL_LIST: file with the shard names passed to --real (baseline: real_baseline.txt = the 24 'auto' shards)
set -euo pipefail
source /hickory/users/n/i/nillmill/nnp/exp/common.sh
RUN=$1; SEED=$2; DATA=$3; REAL_LIST=$4; WORKERS=${5:-8}
cd "$CODE/training"
exec $PY -u train.py --data "$DATA" --out "$RUN" --real $(cat "$REAL_LIST") --quiet vvv_quiet \
    --steps 100000 --batch 256 --lr 2e-3 --views 1 0.5 2 --width 96 --blocks 8 --workers "$WORKERS" --seed "$SEED" \
    ${SYNTH:+--synth "$SYNTH" --synth-frac "${SYNTH_FRAC:-0}"} ${SHAPES:+--shapes "$SHAPES" --shape-frac "${SHAPE_FRAC:-0}"} ${EXTRA_TRAIN:-}
