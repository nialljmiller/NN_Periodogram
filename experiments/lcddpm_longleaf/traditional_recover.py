#!/usr/bin/env python3
"""On the large Gaia-confirmed sample: (a) Lomb-Scargle and PDM best periods on the benchmark grid
(2/T to fmax, 3 samples per 1/T; benchmark_classical.search), verdicts as error_analysis.classify;
(b) a model-independent recoverability test: weighted 3-harmonic Fourier fit at the true period vs a
constant, F-test p-value, times the number of grid frequencies (a Bonferroni trials factor).
    python traditional_recover.py SAMPLE.npz OUT.jsonl"""
import json, sys
from pathlib import Path
import numpy as np, torch
from scipy.stats import f as fdist
sys.path.insert(0, "/hickory/users/n/i/nillmill/nnp/code/training"); sys.path.insert(0, "/hickory/users/n/i/nillmill/nnp/code")
from benchmark_classical import search
from error_analysis import classify
FMAX = 10.0
def harmonic_test(t, m, e, f, K=3):
    w = 1 / np.clip(e, 1e-4, None) ** 2
    cols = [np.ones_like(t)]
    for k in range(1, K + 1):
        cols += [np.sin(2 * np.pi * k * f * t), np.cos(2 * np.pi * k * f * t)]
    X = np.stack(cols, 1); sw = np.sqrt(w)
    beta = np.linalg.lstsq(X * sw[:, None], m * sw, rcond=None)[0]
    chi_full = np.sum(w * (m - X @ beta) ** 2)
    mu = np.sum(w * m) / np.sum(w); chi0 = np.sum(w * (m - mu) ** 2)
    d1, d2 = 2 * K, len(t) - 2 * K - 1
    F = ((chi0 - chi_full) / d1) / max(chi_full / d2, 1e-30)
    return float(F), float(fdist.logsf(F, d1, d2) / np.log(10)), float(1 - chi_full / chi0)
z = np.load(sys.argv[1]); meta = json.loads(str(z["meta"])); off = z["offsets"]
out = Path(sys.argv[2]); done = {json.loads(l)["i"] for l in open(out)} if out.exists() else set()
dev = torch.device("cuda")
with open(out, "a") as fo:
    for i, r in enumerate(meta):
        if i in done: continue
        t, m, e = (z[k][off[i]:off[i + 1]].astype(float) for k in ("time", "mag", "err"))
        span = np.ptp(t); f_true = 1 / r["p_true"]
        n_trials = (FMAX - 2 / span) * 3 * span
        F, log10p, r2 = harmonic_test(t, m, e, f_true)
        row = {"i": i, "survey": r["survey"], "cls": r["cls"], "n": len(t), "p_true": r["p_true"],
               "F3": F, "log10_p3": log10p, "r2_3": r2, "log10_trials": float(np.log10(n_trials)),
               "recoverable": bool(log10p + np.log10(n_trials) < -3)}
        for meth in ("ls", "pdm"):
            p = float(search(t, m, e, meth, FMAX, dev))
            row["p_" + meth] = p; row["v_" + meth] = classify(1 / p, f_true, span)
        fo.write(json.dumps(row) + "\n")
        if i % 500 == 0: print(i, flush=True)
print("done", len(meta))
