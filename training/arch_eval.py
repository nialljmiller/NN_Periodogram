#!/usr/bin/env python3
"""Run search-pipeline variants end to end on the validation sample: accuracy and time per stage.

Every variant shares the released first stage (fast LS + 3-harmonic LS, 40 peaks each and
their harmonics) and the released exact refinement of the winner. They differ in how the
winner is chosen:

  v12                  released: default network (tta 4) on every candidate, ranker on the top ten
  v4                   default network (tta 4) on every candidate, no ranker
  net:NAME             another fold network in place of the default (tta 4), no ranker
  cascade:NAME:K       fold network NAME (tta 1) on every candidate; the K best go to the
                       default network (tta 4) and the ranker           [candidate 2]
  power:K              the K candidates with the strongest periodogram z-score go to the
                       default network and the ranker (no pre-scoring)
  selector:K           the periodogram-reading selector keeps K; default network + ranker
  selector:1           the selector's first choice is the answer; nothing is folded [candidate 1]
  joint                JointNet scores every candidate; its first choice is the answer [candidate 3]

--model NAME=PATH registers fold networks (PeriodsNet weights, or a run directory holding
config.json + best.pt for PeriodsFormer / JointNet); --selector PATH the selector weights.

    python arch_eval.py --sample bench_val_sample.npz --out rows.jsonl --device cuda \
        --model tiny=runs/tiny32/best.pt --selector arch/selector.pt \
        --variants v12 v4 cascade:tiny:20 power:20 selector:20 selector:1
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
from nn_periodogram.classical import gls_fast, mhls_fast, pdm_theta  # noqa: E402
import arch_models as A  # noqa: E402
from cand_data import periodogram_features  # noqa: E402
import train_joint as J  # noqa: E402


class Clock:
    def __init__(self, device):
        self.cuda = torch.device(device).type == "cuda"; self.t = {}; self._t0 = None

    def lap(self, name):
        if self.cuda:
            torch.cuda.synchronize()
        now = time.perf_counter()
        if self._t0 is not None and name:
            self.t[name] = self.t.get(name, 0.0) + now - self._t0
        self._t0 = now


def verdict(p, p_true):
    if abs(p / p_true - 1) < 0.01:
        return "correct"
    for k in range(1, 5):
        for n in range(1, 5):
            if (k, n) != (1, 1) and abs(p / (p_true * k / n) - 1) < 0.01:
                return "harmonic"
    return "wrong"


def propose(t, m, e, device, fmax=10.0, oversample=3.0, n_candidates=40):
    """The released first stage, as in nn_periodogram.periodogram._hybrid_candidates."""
    span = np.ptp(t); df = 1.0 / (oversample * span); fmin = 2.0 / span
    nf = max(1, int(np.floor((fmax - fmin) / df)))
    powers = {"ls": gls_fast(t, m, e, fmin, df, nf, device), "mhls": mhls_fast(t, m, e, fmin, df, nf, 3, device)}
    cands = []
    for name in ("ls", "mhls"):
        cands += P._grid_peaks(powers[name], n_candidates, fmin, df)
    cands = np.array([c * r for c in cands for r in P.HARMONICS])
    cands = np.unique(np.round(cands[(cands >= fmin) & (cands <= fmax)], 12))
    return cands, powers, fmin, df


def shortlist(cands, fap, k=10):
    peaks = []
    for i in np.argsort(fap):
        if all(abs(cands[i] * q[0] - 1) > 0.01 for q in peaks):
            peaks.append((1.0 / cands[i], float(fap[i])))
        if len(peaks) == k:
            break
    return peaks


def refine(t, m, best, df, device):
    fine = np.linspace(1 / best - df, 1 / best + df, 41); fine = fine[fine > 0]
    return 1.0 / fine[int(np.argmin(pdm_theta(t, m, fine, device)))]


@torch.no_grad()
def search(variant, t, m, e, ctx):
    device, net = ctx["device"], ctx["net"]
    ck = Clock(device); ck.lap(None)
    cands, powers, fmin, df = propose(t, m, e, device)
    ck.lap("propose")
    kind, *arg = variant.split(":")
    main, use_ranker, n_pre = net, True, 0
    keep = np.arange(len(cands))
    if kind == "v4":
        use_ranker = False
    elif kind == "net":
        main, use_ranker = ctx["models"][arg[0]], False
    elif kind == "cascade":
        pre = P._score(t, m, cands, ctx["models"][arg[0]], device, 1024, False, e, 1)
        keep = np.sort(np.argsort(pre)[: int(arg[1])]); n_pre = len(cands)
    elif kind in ("power", "selector", "joint"):
        feat = periodogram_features(t, cands, powers, fmin, df)
        if kind == "power":
            keep = np.sort(np.argsort(-np.maximum(feat[:, 2], feat[:, 11]))[: int(arg[0])])
        elif kind == "selector":
            ft = torch.tensor(feat, device=device)[None]
            mask = torch.ones(1, len(cands), dtype=torch.bool, device=device)
            rel = A.relations(torch.tensor(cands, device=device)[None], torch.tensor([df], device=device), mask)
            s = ctx["selector"](ft[..., :0], ft, rel, mask)[0].float().cpu().numpy()
            if int(arg[0]) == 1:
                ck.lap("select")
                best = refine(t, m, 1.0 / cands[int(np.argmax(s))], df, device); ck.lap("refine")
                return best, ck.t, 0
            keep = np.sort(np.argsort(-s)[: int(arg[0])])
        else:
            tc, mc, ec = J.cap(t, m, e)
            s, _, _ = J.forward(ctx["joint"], J.collate([(tc, mc, ec, cands, feat, np.zeros(len(cands), bool), df)]), device)
            ck.lap("joint")
            best = refine(t, m, 1.0 / cands[int(s[0].argmax())], df, device); ck.lap("refine")
            return best, ck.t, len(cands)
    ck.lap("select")
    sub = cands[keep]
    fap = P._score(t, m, sub, main, device, 1024, False, e, 4)
    ck.lap("score")
    peaks = shortlist(sub, fap)
    ranker = getattr(net, "ranker", None)
    if use_ranker and ranker is not None and len(peaks) > 1:
        f = P.shortlist_features(t, m, e, np.array([1 / p for p, _ in peaks]), np.array([q for _, q in peaks]),
                                 powers, fmin, df, net, device, 4)
        sc = ranker(*(torch.tensor(f[k], device=device)[None] for k in ("emb", "scalar", "rel")),
                    torch.ones(1, len(peaks), dtype=torch.bool, device=device))[0]
        peaks = [peaks[int(torch.argmax(sc))]]
    ck.lap("rank")
    best = refine(t, m, peaks[0][0], df, device); ck.lap("refine")
    return best, ck.t, len(sub) + n_pre


def load_fold_model(path, device):
    p = Path(path)
    if p.is_dir():
        cfg = json.load(open(p / "config.json")); st = torch.load(p / "best.pt", map_location="cpu", weights_only=True)
        if cfg.get("encoder") == "former":
            m = A.PeriodsFormer(views=tuple(cfg["views"]), width=cfg["width"], layers=cfg["blocks"])
        elif "K" in cfg:
            m = A.JointNet(width=cfg["width"], blocks=cfg["blocks"], n_feat=st["rank.scalar_mean"].shape[0],
                           d=cfg["d"], layers=cfg["layers"])
        else:
            return hub._load_one({}, p / "best.pt").to(device)
        m.load_state_dict(st)
        return m.eval().to(device)
    return hub._load_one({}, p).to(device)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--sample", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--variants", nargs="+", required=True)
    ap.add_argument("--model", action="append", default=[]); ap.add_argument("--selector"); ap.add_argument("--joint")
    ap.add_argument("--device", default="cuda"); ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--limit", type=int); ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--check", type=int, default=0, help="compare variant v12 with nnp.periodogram on this many stars first")
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    device = torch.device(a.device)
    ctx = {"device": device, "net": P._model(hub.DEFAULT, device, None), "models": {}}
    for spec in a.model:
        name, path = spec.split("=", 1); ctx["models"][name] = load_fold_model(path, device)
    if a.selector:
        st = torch.load(a.selector, map_location="cpu", weights_only=True)
        sel = A.selector(st["scalar_mean"].shape[0], d=st["inp.1.weight"].shape[0],
                         layers=len({k.split(".")[1] for k in st if k.startswith("attn.")}))
        sel.load_state_dict(st); ctx["selector"] = sel.eval().to(device)
    if a.joint:
        ctx["joint"] = load_fold_model(a.joint, device)
    d = dict(np.load(a.sample)); meta = json.loads(str(d["meta"])); off = d["offsets"]
    order = np.random.default_rng(a.seed).permutation(len(meta))[: a.limit]
    done = set()
    if Path(a.out).exists():
        done = {(r["variant"], r["i"], r["device"]) for r in map(json.loads, open(a.out))}
    import nn_periodogram as nnp
    with open(a.out, "a") as fh:
        for n, i in enumerate(order):
            t, m, e = (d[k][off[i]:off[i + 1]].astype(float) for k in ("time", "mag", "err"))
            ok = np.isfinite(t) & np.isfinite(m) & np.isfinite(e) & (e > 0)
            t, m, e = t[ok], m[ok], e[ok]
            info = meta[i]
            if n < a.check:
                ref = nnp.periodogram(t, m, e, device=a.device).best_period
                mine, _, _ = search("v12", t, m, e, ctx)
                print(f"check star {i}: package {ref:.8f}  harness {mine:.8f}  {'SAME' if abs(ref / mine - 1) < 1e-9 else 'DIFFERENT'}", flush=True)
            for v in a.variants:
                if (v, int(i), a.device) in done:
                    continue
                if n == 0:
                    search(v, t, m, e, ctx)                      # warm-up, not timed
                t0 = time.perf_counter()
                try:
                    p, stages, n_folds = search(v, t, m, e, ctx)
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    row = {"variant": v, "i": int(i), "device": a.device, "p": float(p), "v": verdict(p, info["p_true"]),
                           "seconds": round(time.perf_counter() - t0, 5), "folds": int(n_folds),
                           "stages": {k: round(x, 5) for k, x in stages.items()}}
                except Exception as ex:
                    row = {"variant": v, "i": int(i), "device": a.device, "error": str(ex)[:200]}
                row.update(survey=info["survey"], n=int(len(t)))
                fh.write(json.dumps(row) + "\n"); fh.flush()
            if n % 200 == 0:
                print(f"{n} stars  {time.strftime('%H:%M:%S')}", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
