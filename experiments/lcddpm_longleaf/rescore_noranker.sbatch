#!/bin/bash
# Score one finished run (best.pt + ranker.pt) on the large Gaia-confirmed validation sample.
#   sbatch -J nnp-rescore-NAME rescore.sbatch RUNDIR
#SBATCH -p general
#SBATCH -c 32
#SBATCH --mem=96G
#SBATCH -t 12:00:00
#SBATCH -o /hickory/users/n/i/nillmill/nnp/logs/%x_%j.out
set -euo pipefail
source /hickory/users/n/i/nillmill/nnp/exp/common.sh
RUN=$1; BIG=/hickory/users/n/i/nillmill/nnp/bench/val_gaia_all.npz
test -s $RUN/best.pt; 
test -e $RUN/big_tta4_noranker.json && { echo "exists, skip"; exit 0; }
cd $CODE/training
echo "start $(date -Is) $RUN"
$PY -u error_analysis.py --sample $BIG --out $RUN/big_tta4_noranker.json.part --weights $RUN/best.pt --tta 4 --procs 32
mv $RUN/big_tta4_noranker.json.part $RUN/big_tta4_noranker.json
echo "done $(date -Is)"
