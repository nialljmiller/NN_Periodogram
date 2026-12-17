#!/bin/bash
#SBATCH -J nnp-gaiasample -p general -c 2 --mem=32G -t 2:00:00 -o /hickory/users/n/i/nillmill/nnp/logs/%x_%j.out
set -euo pipefail
source /hickory/users/n/i/nillmill/nnp/exp/common.sh
test ! -e /hickory/users/n/i/nillmill/nnp/bench/val_gaia_all.npz
$PY $EXP/make_gaia_val_sample.py $SHARDS /hickory/users/n/i/nillmill/lcddpm/data/labels /hickory/users/n/i/nillmill/nnp/bench/val_gaia_all.npz
