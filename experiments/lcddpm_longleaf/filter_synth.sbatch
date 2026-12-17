#!/bin/bash
#SBATCH -J nnp-filterC4 -p general -c 2 --mem=32G -t 2:00:00 -o /hickory/users/n/i/nillmill/nnp/logs/%x_%j.out
set -euo pipefail
source /hickory/users/n/i/nillmill/nnp/exp/common.sh
L=/hickory/users/n/i/nillmill/lcddpm/synthC4
test ! -e $L/lcddpm_c4b.npz
$PY /hickory/users/n/i/nillmill/nnp/exp/filter_synth.py $L/lcddpm_c4_balanced $L/lcddpm_c4b
