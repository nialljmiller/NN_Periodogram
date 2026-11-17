"""Classify each star's catalogue (or current label) period against Gaia DR3 (3 arcsec):
  confirmed   same within 1%
  harmonic    k/n of Gaia's period (k, n <= 4): kept as is, not counted as confirmed
  different   neither: Gaia's period is then tested on our own light curve (label_verify.py, on Aurora)
  none        no Gaia period
Writes {shard}_gaia_classes.parquet (index, p_cat, status, gaia periods, tables) and {shard}_gaia_todo.json."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from gaia_match import A, STRICT, rel, best, load_gaia, gaia_periods
G, gc = load_gaia()
def classify(df, shard):
    gp = gaia_periods(G, gc, df.ra, df.dec)
    df = df.copy(); df["n_gaia"] = [len(x) for x in gp]
    df["status"] = [best([rel(p, q) for q, _ in x]) or "none" for p, x in zip(df.p_cat, gp)]
    df["status"] = df.status.replace({"same": "confirmed"})
    df["gaia_p"] = [json.dumps(sorted({round(q, 8) for q, _ in x})) for x in gp]
    df["gaia_tab"] = [",".join(sorted({t for _, t in x})) for x in gp]
    df.to_parquet(A + f"{shard}_gaia_classes.parquet")
    todo = [{"index": int(i), "freqs": [1 / q for q in json.loads(g)]} for i, g, s in zip(df["index"], df.gaia_p, df.status) if s == "different"]
    json.dump(todo, open(A + f"{shard}_gaia_todo.json", "w"))
    return df
which = sys.argv[1:]
if "asassn_vsx" in which:
    a = pd.read_csv(A + "asassn_all_pos.csv").rename(columns={"ra_deg": "ra", "dec_deg": "dec"})
    a["p_cat"] = 1 / a.f_cat; a["verified"] = a.f_label.notna()
    a["periodic"] = a.cls.map(lambda c: str(c).split("/")[-1].rstrip(":").upper() in STRICT)
    r = classify(a, "asassn_vsx")
    print("ASAS-SN:", len(r), "stars"); print(pd.crosstab([r.periodic, r.verified], r.status, margins=True).to_string())
    print("by split:"); print(pd.crosstab(r.split, r.status).to_string())
if "vvv_asassn" in which:
    m = json.load(open(A + "vvv_asassn_meta.json")); pos = pd.read_csv(A + "vvv_asassn_pos.csv").drop_duplicates("sourceid").set_index("sourceid")
    v = pd.DataFrame({"index": range(len(m)), "sourceid": [x["sourceid"] for x in m], "split": [x["split"] for x in m], "p_cat": [x["period"] for x in m]})
    v["ra"] = pos.ra.reindex(v.sourceid).values; v["dec"] = pos["dec"].reindex(v.sourceid).values
    v = v[v.ra.notna()]
    r = classify(v, "vvv_asassn")
    print("\nVVV with ASAS-SN labels:", len(r), "stars"); print(pd.crosstab(r.split, r.status, margins=True).to_string())
if "vvv_real" in which:
    ids = np.load(A + "vvv_real_sourceid.npy"); rd = np.load(A + "vvv_real_radec.npy"); mt = json.load(open(A + "vvv_real_meta_small.json"))
    v = pd.DataFrame({"index": range(len(ids)), "sourceid": ids, "ra": rd[:, 0], "dec": rd[:, 1], "split": mt["split"], "type": mt["type"],
                      "p_cat": 1 / np.array(mt["f_cand"]), "f_label": mt["f_label"]})
    v["labelled"] = v.f_label.notna()
    v.loc[v.labelled, "p_cat"] = 1 / v.f_label[v.labelled]
    r = classify(v, "vvv_real")
    print("\nVVV (PRIMVS candidates; our LS/PDM labels where they exist):", len(r), "stars"); print(pd.crosstab(r.labelled, r.status, margins=True).to_string())
    print("by split:"); print(pd.crosstab(r.split, r.status).to_string())
