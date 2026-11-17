"""Assemble the Gaia-corrected label set (a separate set; the existing *_labels.json files are not touched).

Per star, in order:
  keep        existing label; Gaia has no period, or a harmonic, or a different period our light curve does not support
  confirmed   existing label, and Gaia reproduces the catalogue period within 1%
  both        existing label AND Gaia's different period are each supported by our light curve: kept, flagged
  new         no usable label today; Gaia confirms the catalogue period -> label = catalogue period refined on our light curve
  corrected   no usable label today; catalogue differs from Gaia and our light curve supports Gaia's period -> label = Gaia's period refined
Output per shard: {shard}_labels_gaia.json = [{"index", "freq", "quality"}], and a summary table.
"""
import json, glob, sys
from pathlib import Path
import numpy as np, pandas as pd
A = str(Path.home() / ".cache/nnp_bench/audit") + "/"
def load_parts(pattern):
    out = {}
    for f in sorted(glob.glob(A + "labels/" + pattern)):
        for r in json.load(open(f)): out[r["index"]] = r
    return out
def assemble(shard, cls, f_label, out_name=None, trusted_only=False, own_labels=False):
    ver = load_parts(f"{shard}_gaia_verify_*.json"); ref = load_parts(f"{shard}_refine_*.json")
    rows = []
    for i, st, fl in zip(cls["index"], cls.status, f_label):
        has = fl is not None and np.isfinite(fl)
        v = ver.get(i, {}); r = ref.get(i, {})
        if has and own_labels and st == "different" and v.get("supported"):
            rows.append((i, v["freq"], "corrected"))        # our own LS/PDM label loses to an independent, supported Gaia period
        elif has:
            q = "confirmed" if st == "confirmed" else ("both" if st == "different" and v.get("supported") else "keep")
            rows.append((i, fl, q))
        elif st == "confirmed" and "freq" in r:
            rows.append((i, r["freq"], "new"))
        elif st == "different" and v.get("supported"):
            rows.append((i, v["freq"], "corrected"))
    df = pd.DataFrame(rows, columns=["index", "freq", "quality"])
    if trusted_only:
        df = df[df.quality.isin(["confirmed", "new", "corrected"])]
    json.dump([{"index": int(i), "freq": float(f), "quality": q} for i, f, q in df.itertuples(index=False)],
              open(A + f"labels/{out_name or shard}_labels_gaia.json", "w"))
    m = df.merge(cls[["index", "split"]], on="index")
    return m
pd.set_option("display.width", 200)
a = pd.read_parquet(A + "asassn_vsx_gaia_classes.parquet")
m = assemble("asassn_vsx", a, a.f_label.where(a.f_label.notna(), None))
print(f"ASAS-SN: {int(a.f_label.notna().sum())} labels today -> {len(m)} in the corrected set"); print(pd.crosstab(m.split, m.quality, margins=True).to_string())
va = pd.read_parquet(A + "vvv_asassn_gaia_classes.parquet"); lab = {r["index"]: r["freq"] for r in json.load(open(A + "labels/vvv_asassn_labels.json"))}
m = assemble("vvv_asassn", va, [lab.get(i) for i in va["index"]])
print(f"\nVVV with ASAS-SN labels: {len(lab)} labels today -> {len(m)} in the corrected set"); print(pd.crosstab(m.split, m.quality, margins=True).to_string())
vr = pd.read_parquet(A + "vvv_real_gaia_classes.parquet")
m = assemble("vvv_real", vr, vr.f_label.where(vr.f_label.notna(), None), out_name="vvv_gaia", trusted_only=True, own_labels=True)
print(f"\nVVV training stars: new TRUSTED shard 'vvv_gaia' (Gaia-confirmed or Gaia-corrected only): {len(m)} stars"); print(pd.crosstab(m.split, m.quality, margins=True).to_string())
