#!/usr/bin/env python3
"""For stars whose catalogue period differs from Gaia's: is Gaia's period supported by OUR light curve?

Same test that made the existing labels (verify_periods.py): Lomb-Scargle peak with Baluev FAP < 1e-3
at 1, 2 or 1/2 times the candidate, or phase dispersion lower than at 2000 random frequencies.
If supported, the new label is Gaia's period itself, refined by phase dispersion within +-1/T (as relabel.py).

    python label_verify.py --data SHARDS --shard asassn_vsx --todo asassn_vsx_gaia_todo.json --part 0/8 --out out.json
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[2])); sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nn_periodogram.classical import pdm_theta  # noqa: E402
from train import mapped  # noqa: E402
from verify_periods import verify_one, pdm_check  # noqa: E402

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--shard", required=True); ap.add_argument("--todo", required=True)
    ap.add_argument("--part", default="0/1"); ap.add_argument("--out", required=True)
    ap.add_argument("--refine", action="store_true", help="no support test: just refine each frequency by phase dispersion (Gaia-confirmed periods)")
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    d = mapped(Path(a.data) / a.shard); off = d["offsets"]
    k, n = (int(x) for x in a.part.split("/")); todo = json.load(open(a.todo))[k::n]
    out, t0 = [], time.time()
    for j, row in enumerate(todo):
        i = row["index"]; s, e = int(off[i]), int(off[i + 1])
        t, y, dy = np.asarray(d["time"][s:e], float), np.asarray(d["mag"][s:e], float), np.asarray(d["err"][s:e], float)
        ok = np.isfinite(t) & np.isfinite(y) & np.isfinite(dy) & (dy > 0); t, y, dy = t[ok], y[ok], dy[ok]
        rec = {"index": i, "supported": False}
        if len(t) >= 10:
            if len(t) > 20000:
                kk = np.sort(np.random.default_rng(i).choice(len(t), 20000, replace=False)); t, y, dy = t[kk], y[kk], dy[kk]
            span = np.ptp(t)
            for fc in row["freqs"]:
                if a.refine:
                    fine = np.linspace(fc - 1 / span, fc + 1 / span, 201); fine = fine[fine > 0]
                    p = pdm_check(t, y, [fc], dev) if 1 / 300.0 < fc < 20.0 else None
                    rec.update(supported=bool(p is not None and p["p"] < 1 / 2000), freq=float(fine[int(np.argmin(pdm_theta(t, y, fine, dev)))]), f_gaia=fc)
                    break
                if not (1 / 300.0 < fc < 20.0):
                    continue
                try:
                    res = verify_one(t, y, dy, [fc], dev)
                    if res is not None and res["fap"] < 1e-3:
                        hit = {"method": "ls", "ratio": res["ratio"]}
                    else:
                        p = pdm_check(t, y, [fc], dev)
                        hit = {"method": "pdm", "ratio": p["ratio"]} if p is not None and p["p"] < 1 / 2000 else None
                except Exception as ex:
                    hit = None; rec["error"] = str(ex)[:100]
                if hit:
                    fine = np.linspace(fc - 1 / span, fc + 1 / span, 201); fine = fine[fine > 0]
                    rec.update(supported=True, freq=float(fine[int(np.argmin(pdm_theta(t, y, fine, dev)))]), f_gaia=fc, **hit)
                    break
        out.append(rec)
        if j % 500 == 0:
            print(f"{j}/{len(todo)}  supported {sum(o['supported'] for o in out)}  {time.time() - t0:.0f}s", flush=True)
    json.dump(out, open(a.out, "w"))
    print(f"done: {sum(o['supported'] for o in out)}/{len(out)} supported", flush=True)

if __name__ == "__main__":
    main()
