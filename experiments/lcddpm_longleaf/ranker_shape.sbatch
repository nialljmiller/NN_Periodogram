#!/bin/bash
#SBATCH -p rtx6k_gpu
#SBATCH --qos=gpu_rtx6k
#SBATCH -c 16
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH -o /hickory/users/n/i/nillmill/nnp/logs/%x_%j.out
# Shape-aware ranker on an existing network.  sbatch ranker_shape.sbatch NEWRUN NETRUN RDATA [SYNTH_PATH SYNTH_N]
set -euo pipefail
source /hickory/users/n/i/nillmill/nnp/exp/common.sh
RUN=$1; NET=$2; RDATA=$3; SYN=${4:-}; SYN_N=${5:-0}
test -e "$RUN" && { echo "abort: $RUN exists"; exit 4; }
gpu_check || { echo "abort: GPU in use"; exit 3; }
mkdir -p "$RUN"; ln -s "$NET/best.pt" "$RUN/best.pt"; cp -r "$EXP" "$RUN/exp_snapshot"
cd "$CODE/training"
echo "start $(date -Is) net=$NET rdata=$RDATA synth=$SYN n=$SYN_N"
$PY -u ranker_data.py --data "$RDATA" --split train --per-shard 10000 --seed 1 --device cuda --shape \
    ${SYN:+--synth "$SYN" --synth-n "$SYN_N"} --weights "$RUN/best.pt" --out "$RUN/ranker_train.npz"
$PY -u ranker_data.py --sample "$SAMPLE" --device cuda --shape --weights "$RUN/best.pt" --out "$RUN/ranker_val.npz"
$PY -u train_ranker.py --train "$RUN/ranker_train.npz" --val "$RUN/ranker_val.npz" --out "$RUN/ranker.pt" --epochs 40
echo "done $(date -Is)"
