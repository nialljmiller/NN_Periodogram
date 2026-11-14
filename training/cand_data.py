#!/usr/bin/env python3
"""Candidate tables for architecture experiments (selector, cascade, joint model).

For each star, the package's own candidate stage (_hybrid_candidates, default search) gives
every candidate frequency (about 300). For each candidate this stores

  feat   what the two periodograms say, without folding anything: (log-compressed) robust z-scores of the
         Lomb-Scargle and 3-harmonic Lomb-Scargle power at the candidate, at 2x, 1/2x, 3x,
         1/3x its frequency and at its +-1 and +-2 per sidereal day aliases; raw powers; its
         rank among each periodogram's peaks; log frequency and cycles; and light-curve-wide
         numbers (points, baseline, spectral window at 1/day, 2/day, 1/year, strongest peaks)
  fap    the default network's fold FAP (tta = 1)
  right  whether it is within 1% of the catalogue frequency

    python cand_data.py --data SHARDS --split train --per-shard 3000 --out cand_train.npz
    python cand_data.py --sample bench_val_sample.npz --out cand_val.npz
"""
import argparse
import importlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
P = importlib.import_module("nn_periodogram.periodogram")
from nn_periodogram import hub  # noqa: E402
from train import mapped  # noqa: E402

MAXC = 400
SID = P.SIDEREAL_DAY
RATIOS = (1.0, 2.0, 0.5, 3.0, 1 / 3)
ALIASES = (1 / SID, -1 / SID, 2 / SID, -2 / SID)
N_FEAT = 33


def periodogram_features(t, cands, powers, fmin, df):
    """(C, N_FEAT) float32: see the module docstring. Uses only t, the candidate frequencies
    and the two periodograms, so it costs microseconds per candidate."""
    span = np.ptp(t); C = len(cands)
    cols = [np.log10(cands), np.log10(cands * span)]
    raw, glob = [], []
    ranks = []
    for name in ("ls", "mhls"):
        p = np.asarray(powers[name], float)
        med = np.median(p); s = 1.4826 * np.median(np.abs(p - med)) + 1e-9
        x = np.arange(len(p))

        def z(f):
            pos = (f - fmin) / df
            v = (np.interp(pos, x, p) - med) / s
            v = np.sign(v) * np.log1p(np.abs(v))                 # strong signals reach z of thousands
            return np.where((pos >= 0) & (pos <= len(p) - 1), v, 0.0)
        cols += [z(cands * r) for r in RATIOS] + [z(cands + a) for a in ALIASES]
        raw.append(np.interp((cands - fmin) / df, x, p))
        glob.append((p.max() - med) / s)
        peaks = np.array(P._grid_peaks(p, 40, fmin, df))
        d = np.abs(cands[:, None] - peaks[None, :])                                  # direct peak?
        direct = np.where(d.min(1) < 1e-9, d.argmin(1), 40)
        d_any = np.abs(cands[:, None, None] - peaks[None, :, None] * np.array(P.HARMONICS)[None, None, :]).min(2)
        via = np.where(d_any.min(1) < 1e-9, d_any.argmin(1), 40)                     # peak or one of its harmonics
        ranks += [direct / 40.0, via / 40.0]
    tt = t - t.min()
    win = [np.abs(np.exp(2j * np.pi * f * tt).mean()) for f in (1 / SID, 2 / SID, 1 / P.YEAR)]
    g = [np.log10(len(t)), np.log10(span)] + win + [np.log10(1 + max(v, 0)) for v in glob]
    cols += raw + ranks + [np.full(C, v) for v in g]
    out = np.stack(cols, 1).astype(np.float32)
    assert out.shape[1] == N_FEAT, out.shape
    return np.clip(np.nan_to_num(out), -1e4, 1e4)


def stars_from_shards(data, split, per_shard, seed):
    rng = np.random.default_rng(seed)
    for lpath in sorted(Path(data).glob("*_labels.json")):
        name = lpath.name[:-len("_labels.json")]
        if name == "vvv_real":                         # LS-derived labels: P/2 for contact binaries
            continue
        meta = json.load(open(Path(data) / f"{name}_meta.json"))
        labels = [r for r in json.load(open(lpath)) if meta[r["index"]]["split"] == split]
        rng.shuffle(labels)
        d = mapped(Path(data) / name); off = d["offsets"]
        for r in labels[:per_shard]:
            i = r["index"]
            yield name, name, i, (np.asarray(d["time"][off[i]:off[i + 1]], float), np.asarray(d["mag"][off[i]:off[i + 1]], float),
                                  np.asarray(d["err"][off[i]:off[i + 1]], float)), r["freq"]


def stars_from_sample(path):
    d = dict(np.load(path)); meta = json.loads(str(d["meta"])); off = d["offsets"]
    for i, r in enumerate(meta):
        yield r["survey"], "sample", i, tuple(d[k][off[i]:off[i + 1]].astype(float) for k in ("time", "mag", "err")), 1 / r["p_true"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data"); ap.add_argument("--split", default="train"); ap.add_argument("--per-shard", type=int, default=3000)
    ap.add_argument("--sample"); ap.add_argument("--out", required=True); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--weights"); ap.add_argument("--device", default="cuda"); ap.add_argument("--limit", type=int)
    ap.add_argument("--part", help="k/n: only every n-th star, offset k (run n processes, then --merge)")
    ap.add_argument("--merge", nargs="+", help="concatenate these part files into --out and exit")
    a = ap.parse_args()
    if a.merge:
        parts = [np.load(f) for f in a.merge]
        np.savez(a.out, **{k: np.concatenate([p[k] for p in parts]) for k in parts[0].files})
        print(f"merged {len(a.merge)} parts -> {a.out}: {sum(len(p['df']) for p in parts)} stars")
        return
    device = torch.device(a.device)
    net = P._model(hub.DEFAULT, device, a.weights)
    pk, pn = (int(x) for x in a.part.split("/")) if a.part else (0, 1)
    source = stars_from_sample(a.sample) if a.sample else stars_from_shards(a.data, a.split, a.per_shard, a.seed)
    FEAT, FAP, FR, MASK, RIGHT, SRC, SHARD, IDX, FT, DF = [], [], [], [], [], [], [], [], [], []
    t0, n, nc = time.time(), 0, 0
    for j, (src, shard, idx, (t, m, e), f_true) in enumerate(source):
        if j % pn != pk:
            continue
        ok = np.isfinite(t) & np.isfinite(m) & np.isfinite(e) & (e > 0)
        t, m, e = t[ok], m[ok], e[ok]
        if len(t) < 10 or f_true > 10 or 1 / f_true > np.ptp(t) / 3:
            continue
        with torch.no_grad():
            c = P._hybrid_candidates(t, m, e, None, 10.0, 3.0, 40, net, device, 1024, tta=1)
        cands, fap = c["cands"], c["f_ap"]
        C = min(len(cands), MAXC)
        f = periodogram_features(c["t"], cands[:C], c["powers"], c["fmin"], c["df"])
        feat = np.zeros((MAXC, N_FEAT), np.float16); feat[:C] = f
        fa = np.ones(MAXC, np.float32); fa[:C] = fap[:C]
        fr = np.zeros(MAXC); fr[:C] = cands[:C]
        mask = np.zeros(MAXC, bool); mask[:C] = True
        right = np.zeros(MAXC, bool); right[:C] = np.abs(cands[:C] / f_true - 1) < 0.01
        FEAT.append(feat); FAP.append(fa); FR.append(fr); MASK.append(mask); RIGHT.append(right)
        SRC.append(src); SHARD.append(shard); IDX.append(idx); FT.append(f_true); DF.append(c["df"])
        n += 1; nc += C
        if a.limit and n >= a.limit:
            break
        if n % 1000 == 0:
            R = np.array(RIGHT)
            best = np.array([r[np.argmin(q)] for r, q in zip(RIGHT, FAP)])
            print(f"{n} stars, {time.time() - t0:.0f}s, {nc / n:.0f} candidates/star; truth among candidates "
                  f"{R.any(1).mean():.1%}, network first choice right {best.mean():.1%}", flush=True)
    np.savez(a.out, feat=np.array(FEAT), fap=np.array(FAP), freqs=np.array(FR), mask=np.array(MASK), right=np.array(RIGHT),
             source=np.array(SRC), shard=np.array(SHARD), index=np.array(IDX), f_true=np.array(FT), df=np.array(DF))
    print(f"done: {n} stars -> {a.out} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
