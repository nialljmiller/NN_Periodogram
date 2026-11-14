#!/usr/bin/env python3
"""Candidate 1: a transformer over ALL of a star's candidates that reads only what the
periodograms say (cand_data.py features) and scores every candidate, without folding.

Reports on the validation table, per survey: how often its first choice is the true period,
and recall@K (truth among its K best), next to two orderings that exist today: the default
network's fold FAP (which costs a fold per candidate) and raw Lomb-Scargle power.
With --use-fap the network's fold FAP is an extra input: a ranker over every candidate
rather than the ten best.

    python train_selector.py --train cand_train.npz --val cand_val.npz --out selector.pt
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from arch_models import relations, selector, set_loss  # noqa: E402

KS = (1, 3, 5, 10, 20, 40)


def load(path, use_fap):
    d = np.load(path)
    feat = torch.tensor(d["feat"].astype(np.float32))
    if use_fap:
        fa = torch.tensor(d["fap"]).clamp(1e-7, 1 - 1e-7)
        feat = torch.cat([feat, torch.log10(fa)[..., None], torch.log(fa / (1 - fa))[..., None]], -1)
    return {"feat": feat, "freqs": torch.tensor(d["freqs"]), "mask": torch.tensor(d["mask"]),
            "right": torch.tensor(d["right"]), "df": torch.tensor(d["df"]), "fap": torch.tensor(d["fap"]),
            "source": np.array([str(s) for s in d["source"]])}


def scores(model, d, idx, device, bs=96):
    out = []
    with torch.no_grad():
        for s in range(0, len(idx), bs):
            i = idx[s:s + bs]
            mask = d["mask"][i].to(device); feat = d["feat"][i].to(device)
            rel = relations(d["freqs"][i].to(device), d["df"][i].to(device), mask)
            out.append(model(feat[..., :0], feat, rel, mask).float().cpu())
    return torch.cat(out)


def recall(order_scores, right, mask):
    """order_scores (N, C): higher = better. Returns {K: fraction of stars with a right candidate in the top K}."""
    s = order_scores.masked_fill(~mask, -1e30)
    top = s.argsort(1, descending=True)[:, :max(KS)]
    hit = torch.gather(right, 1, top)
    return {k: hit[:, :k].any(1).float().numpy() for k in KS}


def table(d, idx, sc, label):
    right, mask = d["right"][idx], d["mask"][idx]
    src = d["source"][idx.numpy()]
    rows = {"selector" if label is None else label: recall(sc, right, mask),
            "network FAP": recall(-d["fap"][idx], right, mask),
            "LS power": recall(d["feat"][idx][..., 20], right, mask)}
    out = {}
    for s in ["all"] + sorted(set(src)):
        k = np.ones(len(src), bool) if s == "all" else src == s
        out[s] = {name: {K: round(100 * float(r[K][k].mean()), 1) for K in KS} for name, r in rows.items()}
        out[s]["n"] = int(k.sum()); out[s]["truth among candidates"] = round(100 * float(right[k].any(1).float().mean()), 1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True); ap.add_argument("--val", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=25); ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--batch", type=int, default=64); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--d", type=int, default=128); ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--use-fap", action="store_true")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tr, va = load(a.train, a.use_fap), load(a.val, a.use_fap)
    has = tr["right"].any(1)                                   # only stars whose truth is among the candidates can teach
    perm = torch.randperm(len(has), generator=torch.Generator().manual_seed(a.seed))
    perm = perm[has[perm]]
    cut = len(perm) // 10
    ho, ti = perm[:cut], perm[cut:]
    model = selector(tr["feat"].shape[2], d=a.d, layers=a.layers).to(device)
    m = tr["mask"][ti][..., None].float(); f = tr["feat"][ti]
    mean = (f * m).sum((0, 1)) / m.sum((0, 1))
    std = (((f - mean) ** 2 * m).sum((0, 1)) / m.sum((0, 1))).sqrt().clamp_min(1e-3)
    model.scalar_mean.copy_(mean); model.scalar_std.copy_(std)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-2)
    steps = a.epochs * ((len(ti) + a.batch - 1) // a.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps)
    vidx = torch.arange(len(va["mask"]))
    print(f"train {len(ti)} stars, holdout {len(ho)}, validation {len(vidx)}; features {tr['feat'].shape[2]}", flush=True)
    best = -1
    for ep in range(a.epochs):
        model.train()
        p = ti[torch.randperm(len(ti))]
        for s in range(0, len(p), a.batch):
            i = p[s:s + a.batch]
            mask = tr["mask"][i].to(device); feat = tr["feat"][i].to(device)
            rel = relations(tr["freqs"][i].to(device), tr["df"][i].to(device), mask)
            loss = set_loss(model(feat[..., :0], feat, rel, mask), tr["right"][i].to(device), mask)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        model.eval()
        h = recall(scores(model, tr, ho, device), tr["right"][ho], tr["mask"][ho])
        v = recall(scores(model, va, vidx, device), va["right"], va["mask"])
        print(f"epoch {ep + 1:2d}  loss {loss.item():.3f}  holdout top-1 {100 * h[1].mean():.2f}% top-10 {100 * h[10].mean():.2f}%  "
              f"val top-1 {100 * v[1].mean():.2f}% top-5 {100 * v[5].mean():.2f}% top-20 {100 * v[20].mean():.2f}%", flush=True)
        if h[1].mean() + h[10].mean() > best:                  # chosen on the training holdout only
            best = h[1].mean() + h[10].mean(); torch.save(model.state_dict(), a.out)
    model.load_state_dict(torch.load(a.out, map_location=device, weights_only=True)); model.eval()
    res = table(va, vidx, scores(model, va, vidx, device), "selector+FAP" if a.use_fap else None)
    json.dump(res, open(str(a.out).replace(".pt", "_val.json"), "w"), indent=1)
    for s, r in res.items():
        print(f"\n{s} (n={r['n']}, truth among candidates {r['truth among candidates']}%)   recall@K for K = {KS}")
        for name, v in r.items():
            if isinstance(v, dict):
                print(f"  {name:14s} " + "  ".join(f"{v[K]:5.1f}" for K in KS))


if __name__ == "__main__":
    main()
