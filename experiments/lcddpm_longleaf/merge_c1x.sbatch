#!/bin/bash
#SBATCH -J nnp-mergeC1x -p general -c 2 --mem=96G -t 3:00:00 -o /hickory/users/n/i/nillmill/nnp/logs/%x_%j.out
set -euo pipefail
source /hickory/users/n/i/nillmill/nnp/exp/common.sh
test ! -e /hickory/users/n/i/nillmill/lcddpm/synthC1x/lcddpm_c1x3.npz
$PY /hickory/users/n/i/nillmill/nnp/exp/merge_synth.py /hickory/users/n/i/nillmill/lcddpm/synthC1x/lcddpm_c1x3 /hickory/users/n/i/nillmill/lcddpm/synthC/lcddpm_c_target /hickory/users/n/i/nillmill/lcddpm/synthC1x/lcddpm_c_target_s5 /hickory/users/n/i/nillmill/lcddpm/synthC1x/lcddpm_c_target_s6
