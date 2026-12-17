#!/usr/bin/env python3
"""All validation-split stars whose period Gaia DR3 reproduces within 1% (label quality confirmed or new in the
Gaia label sets), written in the benchmark sample format (time, mag, err, offsets, meta) for error_analysis.py.
Same filters as export_bench_sample.py (>= 10 points, P < span/3, f < fmax).
Groups (meta survey): ASAS-SN (asassn_vsx; truth = catalogue period), VVV (vvv_asassn; truth = ASAS-SN catalogue
period), VVV-PRIMVS (vvv_real; truth = the Gaia-confirmed label).
    python make_gaia_val_sample.py SHARDS LABELS_DIR OUT.npz"""
import json, sys
from pathlib import Path
import numpy as np
shards, labels, out = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
GROUPS = [("ASAS-SN", "asassn_vsx", "asassn_vsx_labels_gaia.json", True),
          ("VVV", "vvv_asassn", "vvv_asassn_labels_gaia.json", True),
          ("VVV-PRIMVS", "vvv_real", "vvv_gaia_labels_gaia.json", False)]
T, M, E, off, meta = [], [], [], [0], []
for survey, shard, lab, catalogue_truth in GROUPS:
    sm = json.load(open(shards / f"{shard}_meta.json"))
    d = {k: np.load(shards / f"{shard}.npyd" / f"{k}.npy", mmap_mode="r") for k in ("time", "mag", "err", "offsets")}
    n0 = len(meta)
    for r in json.load(open(labels / lab)):
        i = r["index"]; m = sm[i]
        if r["quality"] not in ("confirmed", "new") or m["split"] != "val":
            continue
        if catalogue_truth:
            if not m.get("candidate_freqs"):
                continue
            p_true = 1 / m["candidate_freqs"][0]
        else:
            p_true = 1 / r["freq"]
        lo, hi = int(d["offsets"][i]), int(d["offsets"][i + 1])
        t = np.asarray(d["time"][lo:hi], float)
        if len(t) < 10 or not p_true < np.ptp(t) / 3 or not 1 / p_true < 10.0:
            continue
        T.append(t); M.append(np.asarray(d["mag"][lo:hi], float)); E.append(np.asarray(d["err"][lo:hi], float))
        off.append(off[-1] + len(t))
        meta.append({"survey": survey, "shard": shard, "index": int(i),
                     "cls": str(m.get("cls") or "").upper(), "p_true": float(p_true), "quality": r["quality"]})
    print(survey, len(meta) - n0, "stars", flush=True)
np.savez(out, time=np.concatenate(T), mag=np.concatenate(M).astype(np.float32), err=np.concatenate(E).astype(np.float32),
         offsets=np.array(off), meta=json.dumps(meta))
print(len(meta), "stars,", off[-1], "points ->", out)
