import json, glob, os, numpy as np, pandas as pd
from astropy.coordinates import SkyCoord
import astropy.units as u
T = str(__import__('pathlib').Path.home() / '.cache/nnp_bench') + '/'
STRICT = {"E","EA","EB","EW","EC","ED","ESD","RR","RRAB","RRC","RRD","DCEP","CEP","DSCT","HADS","ELL","EB!EW","DCEPS","CWA","CWB","RVA"}
def rel(p, q):
    """p vs q: 'same' (1%), 'harmonic' (k/n, k, n <= 4), else 'different'."""
    if not (np.isfinite(p) and np.isfinite(q) and p > 0 and q > 0): return None
    if abs(p / q - 1) < 0.01: return "same"
    for k in range(1, 5):
        for n in range(1, 5):
            if (k, n) != (1, 1) and abs(p / (q * k / n) - 1) < 0.01: return "harmonic"
    return "different"
def best(rs):
    rs = [r for r in rs if r]
    return None if not rs else ("same" if "same" in rs else "harmonic" if "harmonic" in rs else "different")
# Gaia periods (days), one row per (source, period). rr/cep carry exact positions (3" match);
# the static tables carry only source_id, whose top bits are the HEALPix level-12 pixel (~51" across): 52" match.
from astropy_healpix import HEALPix
HP = HEALPix(nside=4096, order="nested")
G = []
for f in sorted(glob.glob(T + "audit/gaia_*.parquet")):
    name = os.path.basename(f)[5:-8]; d = pd.read_parquet(f)
    if name in ("rr", "cep"):
        for c in ("p1", "p2"):
            x = d[d[c].notna()]; G.append(pd.DataFrame({"ra": x.ra, "dec": x.dec, "P": x[c].astype(float), "tab": name, "exact": True}))
    else:
        lon, lat = HP.healpix_to_lonlat((d.source_id.values // 34359738368).astype("int64"))
        P = d.val.astype(float) if name == "rot" else 1.0 / d.val.astype(float)
        G.append(pd.DataFrame({"ra": lon.deg, "dec": lat.deg, "P": P, "tab": name, "exact": False}))
G = pd.concat(G, ignore_index=True); G = G[np.isfinite(G.P) & (G.P > 0)].reset_index(drop=True)
gc = SkyCoord(G.ra.values * u.deg, G.dec.values * u.deg)
print("Gaia period rows:", len(G), dict(G.tab.value_counts()))
def gaia_periods(ra, dec):
    c = SkyCoord(np.asarray(ra) * u.deg, np.asarray(dec) * u.deg)
    i1, i2, sep, _ = gc.search_around_sky(c, 52 * u.arcsec)
    ok = (sep.arcsec < 3.0) | ~G.exact.values[i2]
    out = [[] for _ in range(len(c))]
    for a, b in zip(i1[ok], i2[ok]): out[a].append((float(G.P.values[b]), G.tab.values[b]))
    return out
def report(df, title, pcol="p_cat"):
    df = df.copy(); gp = gaia_periods(df.ra, df.dec)
    df["n_gaia"] = [len(x) for x in gp]; df["gtab"] = [",".join(sorted({t for _, t in x})) for x in gp]
    df["cat_vs_gaia"] = [best([rel(p, q) for q, _ in x]) for p, x in zip(df[pcol], gp)]
    if "p" in df: df["v12_vs_gaia"] = [best([rel(p, q) for q, _ in x]) for p, x in zip(df["p"], gp)]
    m = df[df.n_gaia > 0]
    print(f"\n=== {title}: {len(df)} stars, {len(m)} with a Gaia DR3 period ({100 * len(m) / len(df):.1f}%)")
    print("catalogue period vs Gaia:", {k: f"{v} ({100 * v / len(m):.0f}%)" for k, v in m.cat_vs_gaia.value_counts().items()})
    print(m.groupby("gtab").cat_vs_gaia.value_counts().unstack(fill_value=0).to_string())
    return df
