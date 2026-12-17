#!/usr/bin/env python3
"""Per-survey accuracy (% within 1% of the catalogue period) of error_analysis.py outputs on the
validation sample, with exact two-sided McNemar tests of every file against the first one.

    python compare.py --sample bench_val_sample.npz --gaia gaia_confirmed_benchmark.json \
        NAME=rows.json [NAME=rows.json ...]

Rows are matched per star (the sample index "i"); only stars present in every file are compared.
Extra groups: "ASAS-SN strict" (strictly periodic classes, as in benchmark_surveys.py) and the
Gaia-confirmed validation subsets of VVV and ASAS-SN (catalogue period = Gaia DR3 period within 1%).
"""
import argparse
import json
import sys
from math import comb
from pathlib import Path

import numpy as np

import os
sys.path.insert(0, os.environ.get("NNP_CODE", "/hickory/users/n/i/nillmill/nnp/code") + "/training")
from benchmark_surveys import STRICT  # noqa: E402


def mcnemar(a, b):
    n01 = sum(x and not y for x, y in zip(a, b)); n10 = sum(y and not x for x, y in zip(a, b))
    n = n01 + n10
    if n == 0:
        return 1.0, n01, n10
    k = min(n01, n10)
    return min(1.0, 2 * sum(comb(n, j) for j in range(k + 1)) / 2 ** n), n01, n10


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", required=True); ap.add_argument("--gaia")
    ap.add_argument("--json-out")
    ap.add_argument("runs", nargs="+", help="NAME=error_analysis_output.json; the first is the reference")
    a = ap.parse_args()
    meta = json.loads(str(np.load(a.sample)["meta"]))
    gaia = json.load(open(a.gaia))["val"] if a.gaia else {}
    names, rows = [], []
    for spec in a.runs:
        name, path = spec.split("=", 1)
        names.append(name); rows.append({r["i"]: r["v"] == "correct" for r in json.load(open(path))})
    common = sorted(set.intersection(*[set(r) for r in rows]))
    groups = {}
    for i in common:
        r = meta[i]; s = r["survey"]
        groups.setdefault(s, []).append(i)
        if s == "ASAS-SN" and r["cls"] in STRICT:
            groups.setdefault("ASAS-SN strict", []).append(i)
        if s in gaia and r["index"] in set(gaia[s]):
            groups.setdefault(f"{s} Gaia-confirmed", []).append(i)
        groups.setdefault("all", []).append(i)
    order = ["OGLE", "Kepler", "TESS", "VVV", "VVV Gaia-confirmed", "ASAS-SN", "ASAS-SN strict",
             "ASAS-SN Gaia-confirmed", "all"]
    out = {}
    print(f"stars in every file: {len(common)}; reference = {names[0]}")
    print(f"{'group':<24}{'n':>6}" + "".join(f"{n:>22}" for n in names))
    for g in order:
        idx = groups.get(g, [])
        if not idx:
            continue
        cells, out[g] = [], {"n": len(idx)}
        for k, (n, r) in enumerate(zip(names, rows)):
            acc = 100 * np.mean([r[i] for i in idx])
            cell = f"{acc:6.1f}"
            out[g][n] = {"acc": acc}
            if k:
                p, lost, gained = mcnemar([rows[0][i] for i in idx], [r[i] for i in idx])
                cell += f" p={p:.2g} +{gained}/-{lost}"
                out[g][n].update(p=p, gained=gained, lost=lost)
            cells.append(f"{cell:>22}")
        print(f"{g:<24}{len(idx):>6}" + "".join(cells))
    if a.json_out:
        json.dump(out, open(a.json_out, "w"), indent=1)


if __name__ == "__main__":
    main()
