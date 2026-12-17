#!/bin/bash
# Stage (c): validation benchmark (val split only; the test split is never touched).
# error_analysis.py on the 2,320-star val sample, tta 4, CPU, with this run's ranker (= the v1.2 pipeline)
# and without it (network alone); then per-survey accuracy + McNemar against the released v1.2 rows
# computed on this cluster (bench/ref_release_ranker_argus.json, from smoke.sbatch) when present.
#   bash stage_eval.sh RUNDIR [PROCS]
set -euo pipefail
source /hickory/users/n/i/nillmill/nnp/exp/common.sh
RUN=$1; PROCS=${2:-8}     # each process holds the whole 1.2 GB sample: 8 procs ~ 10 GB RAM
cd "$CODE/training"
$PY -u error_analysis.py --sample "$SAMPLE" --out "$RUN/val_tta4_ranker.json" --weights "$RUN/best.pt" \
    --tta 4 --ranker "$RUN/ranker.pt" --procs "$PROCS"
$PY -u error_analysis.py --sample "$SAMPLE" --out "$RUN/val_tta4_noranker.json" --weights "$RUN/best.pt" \
    --tta 4 --procs "$PROCS"
REF=/hickory/users/n/i/nillmill/nnp/bench/ref_release_ranker_argus.json
[ -s "$REF" ] || REF=/hickory/users/n/i/nillmill/nnp/bench/errors_v4_tta4_ranker.json     # Mac rows of the release
$PY "$EXP/compare.py" --sample "$SAMPLE" --gaia "$GAIA" --json-out "$RUN/val_compare.json" \
    v1.2_release="$REF" run_ranker="$RUN/val_tta4_ranker.json" run_noranker="$RUN/val_tta4_noranker.json" \
    | tee "$RUN/val_compare.txt"
