"""Gaia DR3 periods matched to our stars at 3 arcsec (exact Gaia positions for every table).

G: one row per (Gaia source, period in days). gaia_periods(ra, dec) -> per star list of (period, table).
rel(p, q): 'same' (1%), 'harmonic' (k/n, k, n <= 4), 'different'.
"""
import glob, os
from pathlib import Path
import numpy as np, pandas as pd
from astropy.coordinates import SkyCoord
import astropy.units as u
A = str(Path.home() / ".cache/nnp_bench/audit") + "/"
STRICT = {"E","EA","EB","EW","EC","ED","ESD","RR","RRAB","RRC","RRD","DCEP","CEP","DSCT","HADS","ELL","EB!EW","DCEPS","CWA","CWB","RVA"}
def rel(p, q):
    if not (np.isfinite(p) and np.isfinite(q) and p > 0 and q > 0): return None
    if abs(p / q - 1) < 0.01: return "same"
    for k in range(1, 5):
        for n in range(1, 5):
            if (k, n) != (1, 1) and abs(p / (q * k / n) - 1) < 0.01: return "harmonic"
    return "different"
def best(rs):
    rs = [r for r in rs if r]
    return None if not rs else ("same" if "same" in rs else "harmonic" if "harmonic" in rs else "different")
def load_gaia(pos_files=("gaia_exact_pos.parquet",)):
    pos = pd.concat([pd.read_parquet(A + f) for f in pos_files if os.path.exists(A + f)]).drop_duplicates("source_id")
    G = []
    for f in sorted(glob.glob(A + "gaia_*.parquet")):
        name = os.path.basename(f)[5:-8]
        if name not in ("rr", "cep", "ms", "rot", "lpv", "st", "eb"): continue
        d = pd.read_parquet(f)
        if name in ("rr", "cep"):
            for c in ("p1", "p2"):
                x = d[d[c].notna()]; G.append(pd.DataFrame({"source_id": x.source_id, "ra": x.ra, "dec": x.dec, "P": x[c].astype(float), "tab": name}))
        else:
            x = d.merge(pos[["source_id", "ra", "dec"]], on="source_id")
            G.append(pd.DataFrame({"source_id": x.source_id, "ra": x.ra, "dec": x.dec,
                                   "P": x.val.astype(float) if name == "rot" else 1.0 / x.val.astype(float), "tab": name}))
    G = pd.concat(G, ignore_index=True); G = G[np.isfinite(G.P) & (G.P > 0)].reset_index(drop=True)
    return G, SkyCoord(G.ra.values * u.deg, G.dec.values * u.deg)
def gaia_periods(G, gc, ra, dec, radius=3.0):
    c = SkyCoord(np.asarray(ra, float) * u.deg, np.asarray(dec, float) * u.deg)
    i1, i2, _, _ = gc.search_around_sky(c, radius * u.arcsec)
    out = [[] for _ in range(len(c))]
    for a, b in zip(i1, i2): out[a].append((float(G.P.values[b]), G.tab.values[b]))
    return out
