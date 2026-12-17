#!/bin/bash
# Build the synthetic arm's --data directory: symlinks to every real shard file (npz, unpacked .npyd,
# meta, labels, verified) plus the synthetic shard(s), and the --real list = baseline list + synthetic names.
# Nothing is added to or changed in the real shard directory.
#   bash make_synth_datadir.sh NEWDIR SYNTH_DIR NAME [NAME ...]
# SYNTH_DIR holds NAME.npz, NAME_meta.json, NAME_labels.json for each synthetic shard NAME.
set -euo pipefail
source /hickory/users/n/i/nillmill/nnp/exp/common.sh
NEW=$1; SYN=$2; shift 2
test ! -e "$NEW" || { echo "$NEW exists; use a fresh directory"; exit 1; }
mkdir -p "$NEW"
for f in "$SHARDS"/*; do ln -s "$f" "$NEW/"; done
for n in "$@"; do
    case $n in vvv_real*|*_ecl*|*_eb*|*_dpv*|ogle_*|asassn_vsx*|kepler_eb*|tess_eb*|vvv_asassn*)
        echo "bad synthetic shard name $n (see README_experiment.md)"; exit 1;; esac
    for s in "$n.npz" "${n}_meta.json" "${n}_labels.json"; do test -s "$SYN/$s" || { echo "missing $SYN/$s"; exit 1; }; done
    ln -s "$SYN/$n.npz" "$SYN/${n}_meta.json" "$SYN/${n}_labels.json" "$NEW/"
done
"$PY" - "$SYN" "$@" <<'PYEOF'
import json, sys, numpy as np
syn, names = sys.argv[1], sys.argv[2:]
for n in names:
    meta = json.load(open(f"{syn}/{n}_meta.json")); lab = json.load(open(f"{syn}/{n}_labels.json"))
    d = np.load(f"{syn}/{n}.npz"); off = d["offsets"]
    assert len(off) == len(meta) + 1 and off[0] == 0 and off[-1] == len(d["time"]) == len(d["mag"]) == len(d["err"])
    assert all(r["split"] == "train" for r in meta), "every synthetic row must have split=train"
    idx = [r["index"] for r in lab]; f = np.array([r["freq"] for r in lab])
    assert len(set(idx)) == len(idx) and min(idx) >= 0 and max(idx) < len(meta) and np.all(np.isfinite(f) & (f > 0))
    for k in ("time", "mag", "err"):
        assert np.all(np.isfinite(d[k])), k
    assert np.all(d["err"] > 0)
    print(f"{n}: {len(meta)} rows, {len(lab)} labelled, all split=train, arrays finite")
PYEOF
cp "$EXP/real_baseline.txt" "$NEW/real_list.txt"; printf '%s\n' "$@" >> "$NEW/real_list.txt"
echo "data dir $NEW ready; --real list $NEW/real_list.txt"
