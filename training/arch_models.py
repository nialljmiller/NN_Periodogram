"""Experimental architectures (not part of the released package).

  relations        vectorised relation one-hots between candidates (same rules as
                   nn_periodogram.periodogram.relation_matrix), for hundreds of candidates
  PeriodsFormer    candidate 4: PeriodsNet with the circular CNN replaced by a transformer
                   over the 64 phase bins
  JointNet         candidate 3: a small fold encoder and a transformer over ALL candidates,
                   trained end to end to pick the true period
  The selector (candidate 1) is nn_periodogram.models.CandidateRanker with no fold
  embedding (n_emb = 0): it reads only periodogram features.
"""
import math
import sys
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nn_periodogram.models import RELATIONS, CandidateRanker, CircConv1d, PeriodsNet  # noqa: E402

SID, YEAR = 0.99726957, 365.25
_RATIOS = (1.0, 2.0, 0.5, 3.0, 1 / 3, 1.5, 2 / 3)        # RELATIONS[:7]


def relations(freqs, df, mask):
    """freqs (B, K) float64, df (B,), mask (B, K) bool -> (B, K, K, len(RELATIONS)) float32."""
    fi, fj = freqs[:, :, None], freqs[:, None, :].clamp_min(1e-12)
    r = fi / fj
    out = [((r / v - 1).abs() < 0.01) for v in _RATIOS]
    d = (fi - freqs[:, None, :]).abs()
    tol = torch.clamp(3 * df, min=0.003)[:, None, None]
    out.append(((d - 1 / SID).abs() < tol) | ((d - 2 / SID).abs() < tol))
    K = freqs.shape[1]
    eye = torch.eye(K, dtype=torch.bool, device=freqs.device)[None]
    out.append(((d - 1 / YEAR).abs() < torch.clamp(1.5 * df, min=2e-4)[:, None, None]) & ~eye)
    R = torch.stack(out, -1)
    R = R & mask[:, :, None, None] & mask[:, None, :, None]
    assert R.shape[-1] == len(RELATIONS)
    return R.float()


class PeriodsFormer(nn.Module):
    """Transformer over the phase bins of the multi-resolution fold profile. Same inputs,
    outputs and embed() contract as PeriodsNet. A circular conv stem gives each bin token
    its neighbourhood; position is a circular (sin/cos of phase) encoding, so the model is
    equivariant to where phase zero falls only as far as it learns to be (the CNN is exactly)."""
    input_kind = "binned"

    def __init__(self, views=(1.0, 0.5, 2.0), width=96, layers=4, heads=4, n_global=3, n_bins=64):
        super().__init__()
        self.views = tuple(views)
        n_in = 16 * len(self.views)
        self.stem = nn.Sequential(CircConv1d(n_in, width, 5), nn.GroupNorm(8, width), nn.ReLU())
        k = torch.arange(1, 9)[None, :] * (2 * math.pi * torch.arange(n_bins)[:, None] / n_bins)
        self.register_buffer("pos_base", torch.cat([k.sin(), k.cos()], 1))        # (n_bins, 16)
        self.pos = nn.Linear(16, width)
        layer = nn.TransformerEncoderLayer(width, heads, 2 * width, dropout=0.0, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(width)
        self.glob = nn.Sequential(nn.Linear(n_global, 32), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(2 * width + 32, 128), nn.ReLU(), nn.Linear(128, 1))

    def embed(self, x, g):
        h = self.stem(x).transpose(1, 2) + self.pos(self.pos_base)[None]
        h = self.norm(self.enc(h))
        return torch.cat([h.mean(1), h.amax(1), self.glob(g)], 1)

    def logits(self, x, g):
        return self.head(self.embed(x, g)).squeeze(-1)

    def forward(self, x, g):
        return torch.sigmoid(self.logits(x, g))


class JointNet(nn.Module):
    """One model for the whole decision: a small fold encoder summarises every candidate's
    fold (P, 2P, P/2 side by side), and a transformer over all the candidates (their fold
    summaries, periodogram features and pairwise relations) scores them together."""

    def __init__(self, views=(1.0, 0.5, 2.0), width=48, blocks=4, n_feat=33, d=128, layers=3, dropout=0.1):
        super().__init__()
        self.views = tuple(views)
        self.enc = PeriodsNet(views=views, width=width, dilations=((1, 2, 4, 8) * 4)[:blocks])
        self.rank = CandidateRanker(n_emb=2 * width + 32, n_scalar=n_feat, d=d, layers=layers, dropout=dropout)

    def forward(self, x, g, feat, rel, mask):
        """x (B*K, C, bins), g (B*K, 3), feat (B, K, n_feat), rel (B, K, K, R), mask (B, K) -> (B, K) scores."""
        B, K = mask.shape
        emb = self.enc.embed(x, g).view(B, K, -1)
        return self.rank(emb, feat, rel, mask)


def selector(n_feat, d=128, layers=3, dropout=0.1):
    """Candidate 1: transformer over candidates that reads periodogram features only."""
    return CandidateRanker(n_emb=0, n_scalar=n_feat, d=d, layers=layers, dropout=dropout)


def set_loss(scores, right, mask):
    """-log of the probability mass on the right candidates (any of them counts)."""
    neg = torch.finfo(scores.dtype).min
    all_ = torch.logsumexp(scores.masked_fill(~mask, neg), 1)
    good = torch.logsumexp(scores.masked_fill(~(right & mask), neg), 1)
    return (all_ - good).mean()
