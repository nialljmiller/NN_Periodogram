#!/usr/bin/env python3
"""Copy a synthetic shard keeping only curves NN_Periodogram training can use: span >= 3 periods,
span > 2/F_MAX (0.1 d) and label frequency < F_MAX (20/d).  python filter_synth.py SRC_PREFIX DST_PREFIX"""
import json, sys
import numpy as np
src, dst = sys.argv[1], sys.argv[2]
d = {k: np.load(f"{src}.npyd/{k}.npy", mmap_mode="r") for k in ("time", "mag", "err", "offsets")}
meta = json.load(open(f"{src}_meta.json")); lab = {r["index"]: r["freq"] for r in json.load(open(f"{src}_labels.json"))}
off = d["offsets"]; keep = []
for i in range(len(meta)):
    t = d["time"][off[i]:off[i + 1]]; span = float(t.max() - t.min()) if len(t) > 1 else 0.0
    f = lab.get(i)
    if f and len(t) >= 10 and span > 0.11 and span >= 3 / f and f < 20.0:
        keep.append(i)
T, M, E, O, NM, NL = [], [], [], [0], [], []
for j, i in enumerate(keep):
    a, b = off[i], off[i + 1]
    T.append(d["time"][a:b]); M.append(d["mag"][a:b]); E.append(d["err"][a:b]); O.append(O[-1] + b - a)
    NM.append({**meta[i], "sourceid": meta[i]["sourceid"]}); NL.append({"index": j, "freq": lab[i]})
arrs = dict(time=np.concatenate(T), mag=np.concatenate(M), err=np.concatenate(E), offsets=np.array(O))
np.savez(f"{dst}.npz", **arrs)
import os; os.makedirs(f"{dst}.npyd")
for k, v in arrs.items(): np.save(f"{dst}.npyd/{k}.npy", v)
open(f"{dst}.npyd/done", "w").close()
json.dump(NM, open(f"{dst}_meta.json", "w")); json.dump(NL, open(f"{dst}_labels.json", "w"))
from collections import Counter
print(len(meta), "->", len(keep), dict(Counter(m["survey"] for m in NM)))
