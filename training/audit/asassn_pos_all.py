import json, sys, pandas as pd
from pyasassn.client import SkyPatrolClient
S = "/media/nill/Musak/nn_periodogram/shards/asassn_vsx"
meta = json.load(open(S + "_meta.json")); lab = {r["index"]: r["freq"] for r in json.load(open(S + "_labels.json"))}
rows = [{"index": i, "asas_sn_id": int(str(m["sourceid"]).split(":")[0]), "split": m["split"], "cls": m["cls"],
         "f_label": lab.get(i), "f_cat": m["candidate_freqs"][0]} for i, m in enumerate(meta)]
df = pd.DataFrame(rows)
c = SkyPatrolClient(verbose=False)
import time
parts = []
for lo in range(-90, 90, 10):
    for attempt in range(6):
        try:
            parts.append(c.adql_query("SELECT asas_sn_id, ra_deg, dec_deg, name, variability_type, period, period_flag, ref_bibcode_1 "
                                      f"FROM aavsovsx WHERE period > 0 AND dec_deg >= {lo} AND dec_deg < {lo + 10}"))
            break
        except Exception as ex:
            print("retry", lo, str(ex)[:60], flush=True); time.sleep(10)
    else:
        raise SystemExit(f"band {lo} failed")
cat = pd.concat(parts)
cat = cat.drop_duplicates("asas_sn_id")
out = df.merge(cat, on="asas_sn_id", how="left")
out.to_csv("/tmp/asassn_all_pos.csv", index=False)
print(len(df), "stars;", out.ra_deg.notna().sum(), "with coordinates;", dict(out.split.value_counts()))
