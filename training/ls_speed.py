#!/usr/bin/env python3
"""Candidate 5: is a non-uniform-FFT periodogram (nifty-ls) faster than the package's own
first stage, on the same frequency grid?

For light curves from the benchmark sample, on the default search grid (2/T to 10/day,
3 samples per 1/T), times
  ours   gls_fast (Lomb-Scargle) and mhls_fast (3-harmonic), PyTorch, Press & Rybicki method
  nifty  nifty_ls.lombscargle with nterms = 1 and nterms = 3 (finufft on CPU, cufinufft on GPU)
and checks that both find the same strongest peak. Best of 3 runs after a warm-up.

    python ls_speed.py --sample modes_sample.npz --out ls_speed.json --threads 8
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nn_periodogram.classical import gls_fast, mhls_fast  # noqa: E402


def best_of(fn, sync, n=3):
    fn(); sync()
    out = []
    for _ in range(n):
        t0 = time.perf_counter(); r = fn(); sync(); out.append(time.perf_counter() - t0)
    return min(out), r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=8); ap.add_argument("--per-bin", type=int, default=12)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    import nifty_ls
    d = dict(np.load(a.sample)); meta = json.loads(str(d["meta"])); off = d["offsets"]
    n = np.diff(off)
    edges = [10, 100, 1000, 10000, 10 ** 7]
    rng = np.random.default_rng(0); pick = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        k = np.flatnonzero((n >= lo) & (n < hi)); pick += list(rng.permutation(k)[: a.per_bin])
    rows = []
    gpu = torch.cuda.is_available()
    nosync = lambda: None                                                        # noqa: E731
    csync = torch.cuda.synchronize if gpu else nosync
    for i in pick:
        t, m, e = (d[k][off[i]:off[i + 1]].astype(float) for k in ("time", "mag", "err"))
        ok = np.isfinite(t) & np.isfinite(m) & np.isfinite(e) & (e > 0); t, m, e = t[ok], m[ok], e[ok]
        o = np.argsort(t); t, m, e = t[o], m[o], e[o]
        span = np.ptp(t); df = 1 / (3 * span); fmin = 2 / span; nf = int(np.floor((10.0 - fmin) / df))
        fmax = fmin + df * (nf - 1)
        row = {"i": int(i), "survey": meta[i]["survey"], "n": int(len(t)), "nf": nf}
        cases = {"ours_ls_cpu": (lambda: gls_fast(t, m, e, fmin, df, nf, "cpu"), nosync),
                 "ours_mhls_cpu": (lambda: mhls_fast(t, m, e, fmin, df, nf, 3, "cpu"), nosync),
                 "nifty_ls_cpu": (lambda: nifty_ls.lombscargle(t, m, e, fmin=fmin, fmax=fmax, Nf=nf, backend="finufft",
                                                               nthreads=a.threads).power, nosync),
                 "nifty_3term_cpu": (lambda: nifty_ls.lombscargle(t, m, e, fmin=fmin, fmax=fmax, Nf=nf, nterms=3,
                                                                  backend="finufft_chi2", nthreads=a.threads).power, nosync)}
        if gpu:
            cases.update({"ours_ls_gpu": (lambda: gls_fast(t, m, e, fmin, df, nf, "cuda"), csync),
                          "ours_mhls_gpu": (lambda: mhls_fast(t, m, e, fmin, df, nf, 3, "cuda"), csync),
                          "nifty_ls_gpu": (lambda: nifty_ls.lombscargle(t, m, e, fmin=fmin, fmax=fmax, Nf=nf,
                                                                        backend="cufinufft").power, csync),
                          "nifty_3term_gpu": (lambda: nifty_ls.lombscargle(t, m, e, fmin=fmin, fmax=fmax, Nf=nf, nterms=3,
                                                                           backend="cufinufft_chi2").power, csync)})
        res = {}
        for name, (fn, sync) in cases.items():
            try:
                row[name], res[name] = best_of(fn, sync)
            except Exception as ex:
                row[name] = None; row[name + "_error"] = str(ex)[:120]
        for a_, b_ in (("ours_ls_cpu", "nifty_ls_cpu"), ("ours_mhls_cpu", "nifty_3term_cpu")):
            if a_ in res and b_ in res:
                row[f"same_peak_{a_.split('_')[1]}"] = bool(abs(int(np.argmax(np.asarray(res[a_]))) - int(np.argmax(np.asarray(res[b_])))) <= 1)
        rows.append(row)
        print(json.dumps(row), flush=True)
    json.dump(rows, open(a.out, "w"))


if __name__ == "__main__":
    main()
