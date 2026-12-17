#!/bin/bash
#SBATCH -p general
#SBATCH -c 16
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH -o /hickory/users/n/i/nillmill/nnp/logs/%x_%j.out
# Checks before / beside the baseline runs (no model is kept from here):
#  1. train.py 300 steps (GPU memory, step speed, zero-val patch is a no-op for the real shards)
#  2. ranker_data.py on 200 train + 200 val stars with the released v4 (seconds per star), train_ranker 1 epoch
#  3. the val sample regenerated from the cluster shards equals the Mac copy
#  4. released v1.2 (v4 + ranker) on the val sample here vs the Mac rows -> bench/ref_release_ranker_argus.json
set -uo pipefail
source /hickory/users/n/i/nillmill/nnp/exp/common.sh
cd /hickory/users/n/i/nillmill/nnp
S=/hickory/users/n/i/nillmill/nnp/runs/smoke_$SLURM_JOB_ID; mkdir -p $S
REL=/hickory/users/n/i/nillmill/nnp/release
echo "job $SLURM_JOB_ID on $(hostname) $(date)"
gpu_check || { echo "abort: GPU in use"; exit 3; }
start_monitor $S/monitor.log
cd $CODE/training
echo "=== 1 train smoke $(date +%T)"
$PY -u train.py --data $SHARDS --out $S/train --real $(cat $EXP/real_baseline.txt) --quiet vvv_quiet \
    --steps 300 --batch 256 --views 1 0.5 2 --workers 8 --seed 1; echo "exit $?"
nvidia-smi --query-gpu=memory.used --format=csv
echo "=== 2 ranker_data smoke $(date +%T)"
/usr/bin/time -v $PY -u ranker_data.py --data $SHARDS --split train --per-shard 10000 --seed 1 --device cuda \
    --weights $REL/nn_periodogram_v4.pt --out $S/rk_train.npz --limit 200 2>&1 | grep -v -i warn | tail -25; echo "exit $?"
/usr/bin/time -v $PY -u ranker_data.py --sample $SAMPLE --device cuda --weights $REL/nn_periodogram_v4.pt \
    --out $S/rk_val.npz --limit 200 2>&1 | grep -v -i warn | grep -E "done|Elapsed|Maximum resident"; echo "exit $?"
$PY -u train_ranker.py --train $S/rk_train.npz --val $S/rk_val.npz --out $S/rk.pt --epochs 1; echo "exit $?"
echo "=== 3 val sample regenerated $(date +%T)"
$PY -u export_bench_sample.py --data $SHARDS --out $S/bench_val_sample_argus.npz --split val --n 600 --seed 11 --fmax 10
$PY - <<PYEOF
import numpy as np
a, b = np.load("$SAMPLE"), np.load("$S/bench_val_sample_argus.npz")
for k in ("time", "mag", "err", "offsets", "meta"):
    print(k, "IDENTICAL" if np.array_equal(a[k], b[k]) else "DIFFERENT")
PYEOF
echo "=== 4 released v1.2 on the val sample $(date +%T)"
/usr/bin/time -v $PY -u error_analysis.py --sample $SAMPLE --out $S/ref_release_ranker.json \
    --weights $REL/nn_periodogram_v4.pt --tta 4 --ranker $REL/nn_periodogram_ranker_v4.pt --procs 8 2>&1 \
    | grep -v -i warn | grep -E -v "^\s+(Page|Volun|Invol|Swap|File|Socket|Signal|Average|Exit|Minor|Major|Percent|System|User)"
$PY $EXP/compare.py --sample $SAMPLE --gaia $GAIA mac_release=/hickory/users/n/i/nillmill/nnp/bench/errors_v4_tta4_ranker.json \
    argus_release=$S/ref_release_ranker.json
kill $MONITOR_PID 2>/dev/null
echo "smoke done $(date +%T)"
