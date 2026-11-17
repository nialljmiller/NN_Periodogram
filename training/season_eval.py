#!/usr/bin/env python3
"""Quasi-periodic stars: does a season-averaged proposal stage put the true period among the
candidates, beyond chance, and does the search then find it?

Season-averaged proposals: the light curve is split at gaps > 100 days; Lomb-Scargle and
3-harmonic Lomb-Scargle are computed per season on one grid (step 1/(3 x longest season))
and averaged with weights = points per season. A signal whose phase wanders from year to
year keeps its peak here, where the full-baseline periodogram smears it out. The 40
strongest peaks of each averaged periodogram (and their 2x, 1/2x, 3x, 1/3x) are snapped to
the nearest full-baseline Lomb-Scargle maximum within half a season-grid step, and added
to the released candidates.

Recorded per star, at the released 1% criterion:
  among_std / among_union      true period among released candidates / released + season
  chance_std / chance_union    the same for 20 "true periods" borrowed from other stars of the
                               same survey group (the chance rate of a match)
  v12                          released pipeline
  v12+season                   same, on the union of candidates
  v12+season+ss                union, and each candidate's fold FAP is the better of the
                               full-baseline fold and the season-by-season folds (mean logit
                               over seasons with >= 20 points)

    python season_eval.py --sample bench_val_sample.npz --out season_rows.jsonl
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
from nn_periodogram.classical import gls_fast, mhls_fast  # noqa: E402
import arch_eval as AE  # noqa: E402
from prep_eval import seasons  # noqa: E402

STRICT = {"E", "EA", "EB", "EW", "EC", "ED", "ESD", "RR", "RRAB", "RRC", "RRD", "DCEP", "CEP", "DSCT", "HADS", "ELL",
          "EB!EW", "DCEPS", "CWA", "CWB", "RVA"}


def group(info):
    if info["survey"] != "ASAS-SN":
        return info["survey"]
    return "ASAS-SN periodic" if str(info["cls"]).split("/")[-1].rstrip(":").upper() in STRICT else "ASAS-SN other"


def season_parts(t, min_points=15, min_span=30.0):
    parts, _ = seasons(t, min_points=min_points)
    return [p for p in parts if np.ptp(t[p]) > min_span]


def season_candidates(t, m, e, parts, powers, fmin, df, device, fmax=10.0, n_peaks=40):
    span = max(np.ptp(t[p]) for p in parts); dfs = 1.0 / (3 * span); f0 = max(2.0 / span, fmin)
    nf = int((fmax - f0) / dfs)
    if nf < 10:
        return np.array([])
    wsum = sum(len(p) for p in parts); out = []
    for fn in (lambda a, b, c: gls_fast(a, b, c, f0, dfs, nf, device), lambda a, b, c: mhls_fast(a, b, c, f0, dfs, nf, 3, device)):
        power = np.zeros(nf)
        for p in parts:
            power += len(p) / wsum * np.asarray(fn(t[p], m[p], e[p]), float)
        out += P._grid_peaks(power, n_peaks, f0, dfs)
    c = np.array([x * r for x in out for r in P.HARMONICS]); c = c[(c >= fmin) & (c <= fmax)]
    ls = np.asarray(powers["ls"], float); half = max(1, int(round(0.5 * dfs / df)))       # snap to the full-baseline maximum
    snapped = []
    for f in c:
        k = int(round((f - fmin) / df)); lo, hi = max(1, k - half), min(len(ls) - 1, k + half + 1)
        if hi <= lo:
            snapped.append(f); continue
        j = lo + int(np.argmax(ls[lo:hi])); x = float(j)
        if 0 < j < len(ls) - 1:
            a, b, cc = ls[j - 1], ls[j], ls[j + 1]; den = a - 2 * b + cc
            if den < 0:
                x += 0.5 * (a - cc) / den
        snapped.append(fmin + df * x)
    return np.unique(np.round(np.concatenate([c, np.array(snapped)]), 12))


@torch.no_grad()
def decide(t, m, e, cands, powers, fmin, df, ctx, parts=None):
    device, net = ctx["device"], ctx["net"]
    fap = P._score(t, m, cands, net, device, 1024, False, e, 4)
    if parts:
        lg = []
        for p in parts:
            if len(p) >= 20:
                f1 = np.clip(P._score(t[p], m[p], cands, net, device, 1024, False, e[p], 1), 1e-7, 1 - 1e-7)
                lg.append(np.log(f1 / (1 - f1)))
        if len(lg) >= 2:
            fs = 1 / (1 + np.exp(-np.mean(lg, 0)))
            fap = np.minimum(fap, fs)
    peaks = AE.shortlist(cands, fap)
    ranker = getattr(net, "ranker", None)
    if ranker is not None and len(peaks) > 1:
        f = P.shortlist_features(t, m, e, np.array([1 / p for p, _ in peaks]), np.array([q for _, q in peaks]),
                                 powers, fmin, df, net, device, 4)
        sc = ranker(*(torch.tensor(f[k], device=device)[None] for k in ("emb", "scalar", "rel")),
                    torch.ones(1, len(peaks), dtype=torch.bool, device=device))[0]
        peaks = [peaks[int(torch.argmax(sc))]]
    return AE.refine(t, m, peaks[0][0], df, device)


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
    pools = {}
    for i in pick:
        pools.setdefault(group(meta[i]), []).append(1 / meta[i]["p_true"])
    crng = np.random.default_rng(11)
    hit = lambda c, f: bool(len(c) and (np.abs(c / f - 1) < 0.01).any())                 # noqa: E731
    with open(a.out, "w") as fh:
        for n, i in enumerate(pick):
            t, m, e = (d[k][off[i]:off[i + 1]].astype(float) for k in ("time", "mag", "err"))
            ok = np.isfinite(t) & np.isfinite(m) & np.isfinite(e) & (e > 0); t, m, e = t[ok], m[ok], e[ok]
            info = meta[i]; f_true = 1 / info["p_true"]; g = group(info)
            row = {"i": int(i), "survey": info["survey"], "group": g, "cls": info["cls"], "n": int(len(t))}
            try:
                cands, powers, fmin, df = AE.propose(t, m, e, device)
                parts = season_parts(t)
                row["seasons"] = len(parts)
                extra = season_candidates(t, m, e, parts, powers, fmin, df, device) if len(parts) >= 2 else np.array([])
                union = np.unique(np.concatenate([cands, extra]))
                fakes = crng.choice(pools[g], 20); fakes = fakes[(fakes >= fmin)]
                row.update(n_std=int(len(cands)), n_union=int(len(union)), among_std=hit(cands, f_true), among_union=hit(union, f_true),
                           chance_std=float(np.mean([hit(cands, f) for f in fakes])) if len(fakes) else None,
                           chance_union=float(np.mean([hit(union, f) for f in fakes])) if len(fakes) else None)
                row["v12"] = AE.verdict(decide(t, m, e, cands, powers, fmin, df, ctx), info["p_true"])
                if len(extra):
                    row["v12+season"] = AE.verdict(decide(t, m, e, union, powers, fmin, df, ctx), info["p_true"])
                    row["v12+season+ss"] = AE.verdict(decide(t, m, e, union, powers, fmin, df, ctx, parts), info["p_true"])
                else:
                    row["v12+season"] = row["v12+season+ss"] = row["v12"]
            except Exception as ex:
                row["error"] = str(ex)[:160]
            fh.write(json.dumps(row) + "\n"); fh.flush()
            if n % 200 == 0:
                print(n, flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
