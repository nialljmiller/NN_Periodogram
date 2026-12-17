#!/bin/bash
#SBATCH -J nnp-trad-recover -p rtx6k_gpu --qos=gpu_rtx6k --gres=gpu:1 -c 8 --mem=48G -t 12:00:00
#SBATCH -o /hickory/users/n/i/nillmill/nnp/logs/%x_%j.out
set -euo pipefail
source /hickory/users/n/i/nillmill/nnp/exp/common.sh
nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv
cd /hickory/users/n/i/nillmill/nnp/code/training
$PY -u /hickory/users/n/i/nillmill/nnp/exp/traditional_recover.py /hickory/users/n/i/nillmill/nnp/bench/val_gaia_all.npz /hickory/users/n/i/nillmill/nnp/bench/val_gaia_all_traditional.jsonl
