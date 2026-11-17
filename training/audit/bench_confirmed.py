"""Gaia-confirmed benchmark for ASAS-SN and VVV: existing per-star results re-scored on the stars whose
catalogue period Gaia DR3 reproduces within 1% (3 arcsec match). No searches are re-run."""
import json, sys
from math import comb
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from gaia_match import A, STRICT, rel, best, load_gaia, gaia_periods
G, gc = load_gaia(); print("Gaia periods with exact positions:", len(G), dict(G.tab.value_counts()))
apos = pd.read_csv(A + "asassn_all_pos.csv").rename(columns={"ra_deg": "ra", "dec_deg": "dec"}).set_index("index")
vmeta = json.load(open(A + "vvv_asassn_meta.json")); vpos = pd.read_csv(A + "vvv_asassn_pos.csv").drop_duplicates("sourceid").set_index("sourceid")
def coords(survey, index):
    if survey == "ASAS-SN":
        r = apos.loc[index]; return r.ra, r.dec
    r = vpos.loc[vmeta[index]["sourceid"]]; return r.ra, r["dec"]
def mc(a, b):
    n01 = sum(x and not y for x, y in zip(a, b)); n10 = sum(y and not x for x, y in zip(a, b)); n = n01 + n10
    return 1.0 if n == 0 else min(1, 2 * sum(comb(n, j) for j in range(min(n01, n10) + 1)) / 2 ** n)
def table(rows, title, methods, ref):
    df = pd.DataFrame(rows); st = df.drop_duplicates(["survey", "index"]).copy()
    c = [coords(s, i) for s, i in zip(st.survey, st["index"])]
    gp = gaia_periods(G, gc, [x[0] for x in c], [x[1] for x in c])
    st["n_gaia"] = [len(x) for x in gp]; st["cat"] = [best([rel(p, q) for q, _ in x]) for p, x in zip(st.p_true, gp)]
    df = df.merge(st[["survey", "index", "n_gaia", "cat"]], on=["survey", "index"])
    print(f"\n===== {title}")
    out = {}
    for survey in ("ASAS-SN", "VVV"):
        d = df[df.survey == survey]; s = st[st.survey == survey]
        print(f"\n{survey}: {len(s)} stars; with a Gaia period {int((s.n_gaia > 0).sum())}; catalogue same as Gaia {int((s.cat == 'same').sum())}, "
              f"harmonic {int((s.cat == 'harmonic').sum())}, different {int((s.cat == 'different').sum())}")
        print(f"  {'method':22s} {'all stars':>10s} {'Gaia-confirmed':>15s} {'harmonic err.':>14s}   p vs {ref} (confirmed)")
        conf = d[d.cat == "same"]; refok = conf[conf.method == ref].set_index("index").v == "correct"
        for m in methods:
            a_ = d[d.method == m]; c_ = conf[conf.method == m].set_index("index")
            ok = (c_.v == "correct").reindex(refok.index)
            print(f"  {m:22s} {100 * (a_.v == 'correct').mean():9.1f}% {100 * ok.mean():14.1f}% {100 * (c_.v == 'harmonic').mean():13.1f}%   {mc(list(refok), list(ok)):.2g}")
        out[survey] = sorted(conf["index"].unique().tolist())
        print(f"  Gaia-confirmed stars: {len(out[survey])}")
    return out
# test split (per-star rows from the v1.2 release benchmark)
rows = []
for f, keep in (("bench_test.jsonl", {"pdm": "PDM", "ls": "Lomb-Scargle"}), ("bench_test_ranker.jsonl", None)):
    for l in open(A + f):
        r = json.loads(l)
        if r["survey"] not in ("ASAS-SN", "VVV"): continue
        if keep is None:
            if r["method"].endswith(":ls+mhls"): rows.append({**{k: r[k] for k in ("survey", "index", "p_true", "v")}, "method": "NN_Periodogram 1.2"})
        elif r["method"] in keep:
            rows.append({**{k: r[k] for k in ("survey", "index", "p_true", "v")}, "method": keep[r["method"]]})
test = table(rows, "TEST split (held out; released v1.2 benchmark rows)", ["NN_Periodogram 1.2", "PDM", "Lomb-Scargle"], "PDM")
# validation split (v1.2 from the 14 Nov architecture run)
meta = json.loads(str(np.load(str(Path.home() / ".cache/nnp_bench/bench_val_sample.npz"))["meta"])); rows = []
for l in open(A + "eval_gpu_windybox.jsonl"):
    r = json.loads(l)
    if r["survey"] in ("ASAS-SN", "VVV") and r["variant"] in ("v12", "v4", "selector:20"):
        m = meta[r["i"]]; rows.append({"survey": r["survey"], "index": m["index"], "p_true": m["p_true"], "v": r["v"],
                                         "method": {"v12": "NN_Periodogram 1.2", "v4": "v4 network, no ranker", "selector:20": "selector keeps 20"}[r["variant"]]})
val = table(rows, "VALIDATION split", ["NN_Periodogram 1.2", "v4 network, no ranker", "selector keeps 20"], "NN_Periodogram 1.2")
json.dump({"test": test, "val": val}, open(A + "gaia_confirmed_benchmark.json", "w"))
print("\nwrote", A + "gaia_confirmed_benchmark.json")
