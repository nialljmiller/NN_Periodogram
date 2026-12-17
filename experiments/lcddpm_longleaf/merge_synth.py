#!/usr/bin/env python3
"""Concatenate synthetic shards into one: python merge_synth.py DST_PREFIX SRC_PREFIX [SRC_PREFIX ...]"""
import json, os, sys
import numpy as np
dst, srcs = sys.argv[1], sys.argv[2:]
T, M, E, O, NM, NL = [], [], [], [0], [], []
for src in srcs:
    d = {k: np.load(f"{src}.npyd/{k}.npy", mmap_mode="r") for k in ("time", "mag", "err", "offsets")}
    meta = json.load(open(f"{src}_meta.json")); lab = {r["index"]: r["freq"] for r in json.load(open(f"{src}_labels.json"))}
    base = len(NM)
    T.append(np.asarray(d["time"])); M.append(np.asarray(d["mag"])); E.append(np.asarray(d["err"]))
    O.extend((O[-1] + np.asarray(d["offsets"][1:]) - d["offsets"][0]).tolist())
    for i, m in enumerate(meta):
        NM.append(m); NL.append({"index": base + i, "freq": lab[i]})
arrs = dict(time=np.concatenate(T), mag=np.concatenate(M), err=np.concatenate(E), offsets=np.array(O))
np.savez(f"{dst}.npz", **arrs); os.makedirs(f"{dst}.npyd")
for k, v in arrs.items(): np.save(f"{dst}.npyd/{k}.npy", v)
open(f"{dst}.npyd/done", "w").close()
json.dump(NM, open(f"{dst}_meta.json", "w")); json.dump(NL, open(f"{dst}_labels.json", "w"))
print(len(NM), "curves", len(arrs["time"]), "points ->", dst)
