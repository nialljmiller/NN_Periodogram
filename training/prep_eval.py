#!/usr/bin/env python3
"""Does light-curve preprocessing help the released search? (diagnostic)

Applies each preprocessing to every validation light curve, then runs the released v1.2
pipeline unchanged (arch_eval.search "v12") and records the verdict and whether the true
period is among the first stage's candidates.

  none      as released
  clip5     drop points more than 5 robust sigma from the median (3 passes)
  clipiso   drop isolated outliers only: more than 5 point-to-point sigma from the median
            of the four nearest points in time
  poly2     subtract a robust quadratic trend in time
  season    subtract each observing season's median (seasons split at gaps > 100 days)
  season+clipiso

Also, for quasi-periodic stars whose phase does not stay coherent over years: 'seasonls'
records whether the true period is at a peak of the season-AVERAGED Lomb-Scargle
periodogram (each season analysed separately, powers averaged), within one grid step or 1%.

    python prep_eval.py --sample bench_val_sample.npz --out prep_rows.jsonl --per-survey 250
"""
import argparse
import importlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
P = importlib.import_module("nn_periodogram.periodogram")
from nn_periodogram import hub  # noqa: E402
from nn_periodogram.classical import gls_fast  # noqa: E402
import arch_eval as AE  # noqa: E402


def mad(x):
    return 1.4826 * np.median(np.abs(x - np.median(x))) + 1e-12


def clip5(t, m, e):
    keep = np.ones(len(t), bool)
    for _ in range(3):
        keep = np.abs(m - np.median(m[keep])) < 5 * mad(m[keep])
    return (t[keep], m[keep], e[keep]) if keep.sum() >= 10 else (t, m, e)


def clipiso(t, m, e):
    n = len(t)
    if n < 12:
        return t, m, e
    o = np.argsort(t); ms = m[o]
    sig = 1.4826 * np.median(np.abs(np.diff(ms) - np.median(np.diff(ms)))) / np.sqrt(2) + 1e-12
    idx = np.arange(n)[:, None] + np.array([-2, -1, 1, 2])[None, :]
    idx = np.clip(idx, 0, n - 1)
    local = np.median(ms[idx], 1)
    keep_s = np.abs(ms - local) < 5 * max(sig, 0.3 * mad(ms))
    keep = np.zeros(n, bool); keep[o] = keep_s
    return (t[keep], m[keep], e[keep]) if keep.sum() >= 10 else (t, m, e)


def poly2(t, m, e):
    x = (t - t.mean()) / max(np.ptp(t), 1e-9)
    w = np.ones(len(t))
    for _ in range(3):                                     # robust: down-weight what the trend does not explain
        c = np.polyfit(x, m, 2, w=w)
        r = m - np.polyval(c, x); w = 1.0 / (1.0 + (r / (2 * mad(r))) ** 2)
    return t, m - np.polyval(c, x) + np.median(m), e


def seasons(t, gap=100.0, min_points=8):
    o = np.argsort(t); cut = np.flatnonzero(np.diff(t[o]) > gap)
    lab = np.zeros(len(t), int); lab[o] = np.searchsorted(cut, np.arange(len(t)), side="left")
    return [np.flatnonzero(lab == k) for k in range(lab.max() + 1) if (lab == k).sum() >= min_points], lab


def season(t, m, e):
    parts, lab = seasons(t)
    if len(parts) < 2:
        return t, m, e
    out = m.copy(); med = np.median(m)
    for k in np.unique(lab):
        s = lab == k
        if s.sum() >= 5:
            out[s] = m[s] - np.median(m[s]) + med
    return t, out, e


PREPS = {"none": lambda t, m, e: (t, m, e), "clip5": clip5, "clipiso": clipiso, "poly2": poly2, "season": season,
         "season+clipiso": lambda t, m, e: clipiso(*season(t, m, e))}


def season_ls_hit(t, m, e, f_true, device):
    """True period at a top-40 peak (or its 2x, 1/2x, 3x, 1/3x) of the season-averaged LS periodogram?"""
    parts, _ = seasons(t)
    parts = [p for p in parts if np.ptp(t[p]) > 30]
    if len(parts) < 2:
        return None
    span = max(np.ptp(t[p]) for p in parts); df = 1 / (3 * span); fmin = 2 / span
    nf = int((10.0 - fmin) / df)
    if f_true < fmin:
        return None
    power = np.zeros(nf)
    for p in parts:
        power += np.asarray(gls_fast(t[p], m[p], e[p], fmin, df, nf, device), float)
    peaks = np.array(P._grid_peaks(power, 40, fmin, df))
    cands = np.concatenate([peaks * r for r in P.HARMONICS])
    return bool((np.abs(cands - f_true) < np.maximum(df, 0.01 * f_true)).any())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--per-survey", type=int, default=250); ap.add_argument("--all", nargs="*", default=["ASAS-SN", "VVV"])
    ap.add_argument("--device", default="cuda"); ap.add_argument("--seed", type=int, default=3)
    a = ap.parse_args()
    device = torch.device(a.device)
    ctx = {"device": device, "net": P._model(hub.DEFAULT, device, None), "models": {}}
    d = dict(np.load(a.sample)); meta = json.loads(str(d["meta"])); off = d["offsets"]
    rng = np.random.default_rng(a.seed); pick = []
    for s in sorted({x["survey"] for x in meta}):
        k = np.array([i for i, x in enumerate(meta) if x["survey"] == s])
        pick += list(k if s in a.all else rng.permutation(k)[: a.per_survey])
    with open(a.out, "w") as fh:
        for n, i in enumerate(pick):
            t, m, e = (d[k][off[i]:off[i + 1]].astype(float) for k in ("time", "mag", "err"))
            ok = np.isfinite(t) & np.isfinite(m) & np.isfinite(e) & (e > 0); t, m, e = t[ok], m[ok], e[ok]
            info = meta[i]; f_true = 1 / info["p_true"]
            row = {"i": int(i), "survey": info["survey"], "cls": info["cls"], "n": int(len(t))}
            for name, fn in PREPS.items():
                try:
                    tt, mm, ee = fn(t, m, e)
                    cands, _, _, _ = AE.propose(tt, mm, ee, device)
                    p, _, _ = AE.search("v12", tt, mm, ee, ctx)
                    row[name] = {"v": AE.verdict(p, info["p_true"]), "among": bool((np.abs(cands / f_true - 1) < 0.01).any()),
                                 "kept": int(len(tt))}
                except Exception as ex:
                    row[name] = {"error": str(ex)[:120]}
            try:
                row["seasonls"] = season_ls_hit(t, m, e, f_true, device)
            except Exception as ex:
                row["seasonls"] = None; row["seasonls_error"] = str(ex)[:120]
            fh.write(json.dumps(row) + "\n"); fh.flush()
            if n % 200 == 0:
                print(n, flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
