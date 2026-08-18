#!/usr/bin/env python3
"""
Characterise the structure of the shipped cross-validation splits.

    python split_structure.py --out ../../../Results

WHY
---
The five predefined folds turn out to be grouped by tissue source site: every one of the
33 sites falls entirely inside a single fold. That is not visible from the splits file and
is not stated in the paper, but it governs how every result in this literature should be
read:

  * No site is shared between training and validation, so site-driven signal cannot leak
    across the split -- a genuine strength.
  * Fold difficulty is therefore confounded with site composition. Event rates differ
    several-fold between sites, so between-fold variance is substantially between-SITE
    variance rather than sampling noise.
  * Any analysis that pools patients across folds confounds site with fold, and with the
    checkpoint that produced each patient's prediction.

Emits T16_split_structure.csv (per site: n, fold, event rate) and prints the summary
statistics quoted in Methods.
"""

import argparse
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

TCGA = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default=str(TCGA / "results/processed/TCGA-BLCA/data_splits.pkl"))
    ap.add_argument("--labels", default=str(TCGA / "results/processed/TCGA-BLCA/labels.csv"))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    cv = pickle.load(open(args.splits, "rb"))["CV"]
    lab = pd.read_csv(args.labels).set_index("case_id")
    lab.index = lab.index.astype(str)

    rows = []
    for f in sorted(cv):
        for p in cv[f]["Val"]:
            p = str(p)
            rows.append({"patient_id": p, "fold": int(f.split()[-1]),
                         "tss": p.split("-")[1],
                         "event": float(lab.loc[p, "event"]) if p in lab.index else np.nan})
    d = pd.DataFrame(rows)

    per_site = (d.groupby("tss")
                  .agg(n=("patient_id", "size"), folds=("fold", "nunique"),
                       fold=("fold", "first"), event_rate=("event", "mean"))
                  .sort_values("n", ascending=False).reset_index())

    ct = pd.crosstab(d.tss, d.fold)
    chi = stats.chi2_contingency(ct)
    nested = int((per_site.folds == 1).sum())

    big = per_site[per_site.n >= 10]
    print(f"  patients {len(d)} | sites {d.tss.nunique()} | folds {d.fold.nunique()}")
    print(f"  sites confined to a single fold: {nested}/{len(per_site)}")
    print(f"  chi2({chi.dof}) = {chi.statistic:.1f}, p = {chi.pvalue:.3g}")
    print(f"  event rate across ALL sites:        {per_site.event_rate.min():.2f} - {per_site.event_rate.max():.2f}")
    print(f"  event rate across sites with n>=10: {big.event_rate.min():.2f} - {big.event_rate.max():.2f} "
          f"({len(big)} sites)")
    print(f"  sites with a single patient: {(per_site.n == 1).sum()}")
    print(f"\n  per-fold: patients, sites, event rate")
    pf = d.groupby("fold").agg(n=("patient_id", "size"), sites=("tss", "nunique"),
                               event_rate=("event", "mean"))
    for k, r in pf.iterrows():
        print(f"    fold {k}: n={int(r.n):3d}  sites={int(r.sites):2d}  event rate={r.event_rate:.3f}")

    out = Path(args.out) / "tables" / "T16_split_structure.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    per_site.to_csv(out, index=False)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
