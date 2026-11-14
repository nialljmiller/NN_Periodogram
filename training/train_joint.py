#!/usr/bin/env python3
"""Candidate 3: train JointNet (small fold encoder + transformer over all candidates) end to end.

Each step takes a few stars from the candidate table (cand_data.py), re-folds each star's
light curve at K of its candidate frequencies (all the right ones plus a random draw of the
rest) and asks the model to put its probability on the right candidates. Light curves are
flipped and time-reversed at random; neither changes the candidate frequencies.

Model selection uses a holdout of training stars; the validation table is only reported
(every candidate of every star, as at inference).

    python train_joint.py --train cand_train.npz --data SHARDS --val cand_val.npz \
        --val-sample bench_val_sample.npz --out runs/joint1
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from arch_models import JointNet, relations, set_loss  # noqa: E402
from nn_periodogram.features import global_features, profile_views, robust_normalise  # noqa: E402
from train import mapped  # noqa: E402

MAX_POINTS = 5000


class LightCurves:
    """Light curves by (shard, index): from the shards directory, or rows of a sample npz."""

    def __init__(self, data=None, sample=None):
        self.data, self.sample, self._s = data, sample, {}

    def get(self, shard, index):
        if shard == "sample":
            if "sample" not in self._s:
                self._s["sample"] = dict(np.load(self.sample))       # read once; NpzFile re-reads per access
            d = self._s["sample"]
        else:
            if shard not in self._s:
                self._s[shard] = mapped(Path(self.data) / shard)
            d = self._s[shard]
        off = d["offsets"]; a, b = int(off[index]), int(off[index + 1])
        t, m, e = (np.asarray(d[k][a:b], float) for k in ("time", "mag", "err"))
        ok = np.isfinite(t) & np.isfinite(m) & np.isfinite(e) & (e > 0)     # as in the candidate stage
        return t[ok], m[ok], e[ok]


def cap(t, m, e, rng=None):
    if len(t) > MAX_POINTS:                      # inference uses a fixed subset; training a fresh one
        keep = np.sort((rng or np.random.default_rng(0)).choice(len(t), MAX_POINTS, replace=False))
        t, m, e = t[keep], m[keep], e[keep]
    return t, m, e


def collate(rows):
    """rows: list of (t, m, e, freqs, feat, right, df). Pads light curves and candidate lists."""
    B = len(rows); L = max(len(r[0]) for r in rows); K = max(len(r[3]) for r in rows)
    T = np.zeros((B, L)); M = np.zeros((B, L), np.float32); E = np.ones((B, L), np.float32); W = np.zeros((B, L), np.float32)
    F = np.ones((B, K)); X = np.zeros((B, K, rows[0][4].shape[1]), np.float32)
    R = np.zeros((B, K), bool); Q = np.zeros((B, K), bool); D = np.zeros(B)
    for i, (t, m, e, f, x, r, df) in enumerate(rows):
        n, k = len(t), len(f)
        T[i, :n] = t - t.min(); M[i, :n] = m; E[i, :n] = e; W[i, :n] = 1
        F[i, :k] = f; X[i, :k] = x; R[i, :k] = r; Q[i, :k] = True; D[i] = df
    return T, M, E, W, F, X, R, Q, D


def forward(model, batch, device, amp=True):
    T, M, E, W, F, X, R, Q, D = (torch.as_tensor(a) for a in batch)
    B, K = F.shape
    w = W.to(device); mask = Q.to(device)
    z, ze = robust_normalise(M.to(device), E.to(device), w)
    g = global_features(z, ze, w)
    rep = lambda a: a.repeat_interleave(K, 0)                                   # noqa: E731
    x = profile_views(rep(T.to(device)), F.reshape(-1).to(device), rep(z), rep(ze), rep(w), model.views, device)
    rel = relations(F.to(device), D.to(device), mask)
    with torch.autocast("cuda", enabled=amp and device.type == "cuda"):
        s = model(x, rep(g), X.to(device), rel, mask)
    return s.float(), R.to(device), mask


class Batches(torch.utils.data.IterableDataset):
    def __init__(self, tab, idx, lcs, stars, K, seed):
        self.tab, self.idx, self.lcs, self.stars, self.K, self.seed = tab, idx, lcs, stars, K, seed

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        rng = np.random.default_rng([self.seed, info.id if info else 0])
        tab = self.tab
        while True:
            rows = []
            for i in rng.choice(self.idx, self.stars):
                t, m, e = cap(*self.lcs.get(str(tab["shard"][i]), int(tab["index"][i])), rng)
                if rng.uniform() < 0.5:
                    m = -m
                if rng.uniform() < 0.25:
                    t = t.max() + t.min() - t
                    o = np.argsort(t); t, m, e = t[o], m[o], e[o]
                c = np.flatnonzero(tab["mask"][i]); r = tab["right"][i][c]
                if len(c) > self.K:
                    good = c[r]; rest = rng.permutation(c[~r])[: self.K - len(good)]
                    c = np.sort(np.concatenate([good, rest])); r = tab["right"][i][c]
                rows.append((t, m, e, tab["freqs"][i][c], tab["feat"][i][c].astype(np.float32), r, float(tab["df"][i])))
            yield collate(rows)


@torch.no_grad()
def evaluate(model, tab, idx, lcs, device, K=None, seed=0):
    """First-choice correctness per star, using every candidate (K=None) or a fixed draw of K."""
    model.eval(); rng = np.random.default_rng(seed); right = np.zeros(len(idx), bool); picks = np.zeros(len(idx), int)
    for n, i in enumerate(idx):
        t, m, e = cap(*lcs.get(str(tab["shard"][i]), int(tab["index"][i])))
        c = np.flatnonzero(tab["mask"][i]); r = tab["right"][i][c]
        if K and len(c) > K:
            good = c[r]; rest = rng.permutation(c[~r])[: K - len(good)]
            c = np.sort(np.concatenate([good, rest])); r = tab["right"][i][c]
        s, _, _ = forward(model, collate([(t, m, e, tab["freqs"][i][c], tab["feat"][i][c].astype(np.float32), r,
                                           float(tab["df"][i]))]), device)
        k = int(s[0].argmax()); right[n] = r[k]; picks[n] = c[k]
    return right, picks


def by_source(tab, idx, right):
    src = np.array([str(s) for s in tab["source"][idx]])
    return {s: round(100 * float(right[src == s].mean()), 1) for s in sorted(set(src))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True); ap.add_argument("--data", required=True)
    ap.add_argument("--val", required=True); ap.add_argument("--val-sample", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=40000); ap.add_argument("--stars", type=int, default=6)
    ap.add_argument("--K", type=int, default=128); ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--width", type=int, default=48); ap.add_argument("--blocks", type=int, default=4)
    ap.add_argument("--d", type=int, default=128); ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--workers", type=int, default=8); ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--eval-every", type=int, default=4000); ap.add_argument("--val-n", type=int, default=500)
    ap.add_argument("--init-encoder", help="PeriodsNet weights to start the fold encoder from (same width/blocks)")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    tab = dict(np.load(a.train)); vtab = dict(np.load(a.val))
    has = np.flatnonzero(tab["right"].any(1)); rng.shuffle(has)
    nh = min(1000, len(has) // 5)
    ho, ti = has[:nh], has[nh:]
    vidx = rng.permutation(len(vtab["mask"]))[: a.val_n]
    lcs = vlcs = LightCurves(data=a.data, sample=a.val_sample)
    model = JointNet(width=a.width, blocks=a.blocks, n_feat=tab["feat"].shape[2], d=a.d, layers=a.layers).to(device)
    if a.init_encoder:
        st = torch.load(a.init_encoder, map_location="cpu", weights_only=True)
        model.enc.load_state_dict(st.get("state_dict", st))
    sub = ti[:5000]; m = tab["mask"][sub][..., None]; f = tab["feat"][sub].astype(np.float32)
    mean = (f * m).sum((0, 1)) / m.sum((0, 1)); std = np.sqrt((((f - mean) ** 2) * m).sum((0, 1)) / m.sum((0, 1))).clip(1e-3)
    model.rank.scalar_mean.copy_(torch.tensor(mean)); model.rank.scalar_std.copy_(torch.tensor(std))
    json.dump(vars(a), open(out / "config.json", "w"))
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.steps)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    loader = iter(torch.utils.data.DataLoader(Batches(tab, ti, lcs, a.stars, a.K, a.seed), batch_size=None,
                                              num_workers=a.workers, prefetch_factor=4 if a.workers else None,
                                              persistent_workers=a.workers > 0))
    base_ho = np.array([tab["right"][i][np.argmin(np.where(tab["mask"][i], tab["fap"][i], 2))] for i in ho])
    base_v = np.array([vtab["right"][i][np.argmin(np.where(vtab["mask"][i], vtab["fap"][i], 2))] for i in vidx])
    print(f"train {len(ti)} stars, holdout {len(ho)}; default network's first choice right: holdout {100 * base_ho.mean():.1f}%, "
          f"validation subset {100 * base_v.mean():.1f}% {by_source(vtab, vidx, base_v)}", flush=True)
    best, log, t0, run = -1, [], time.time(), 0.0
    for step in range(1, a.steps + 1):
        model.train()
        s, right, mask = forward(model, next(loader), device)
        loss = set_loss(s, right, mask)
        opt.zero_grad(); scaler.scale(loss).backward(); scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt); scaler.update(); sched.step()
        run = loss.item() if step == 1 else 0.98 * run + 0.02 * loss.item()
        if step % 200 == 0 and step < 1000:
            print(f"step {step}  loss {run:.3f}  {time.time() - t0:.0f}s", flush=True)
        if step % a.eval_every == 0 or step == a.steps:
            rh, _ = evaluate(model, tab, ho, lcs, device)
            rv, _ = evaluate(model, vtab, vidx, vlcs, device)
            log.append({"step": step, "loss": run, "holdout": float(rh.mean()), "val": float(rv.mean())})
            print(f"step {step}  loss {run:.3f}  holdout {100 * rh.mean():.1f}%  val {100 * rv.mean():.1f}% "
                  f"{by_source(vtab, vidx, rv)}  {time.time() - t0:.0f}s", flush=True)
            if rh.mean() > best:
                best = rh.mean(); torch.save(model.state_dict(), out / "best.pt")
            torch.save(model.state_dict(), out / "last.pt")
            json.dump(log, open(out / "log.json", "w"))
    print("done", flush=True)


if __name__ == "__main__":
    main()
