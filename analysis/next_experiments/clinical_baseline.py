#!/usr/bin/env python3
"""
What do clinical variables alone achieve? The bar every arm has to clear.

    python clinical_baseline.py --out ../../../Results

WHY
---
No arm in this study, or in the paper it replicates, is compared against clinical variables.
That is the first question asked of any prognostic model: a multimodal network is only worth
its complexity if it beats what a clinician already knows. The comparison is absent here and
absent from the source publication.

WHAT IS AVAILABLE
`TCGA-BLCA.csv` carries age, sex, tissue source site and oncotree code.
  * oncotree_code is constant (all BLCA) and carries no information.
  * SITE CANNOT BE USED AS A PREDICTOR. The five folds are site-disjoint -- every one of the
    33 sites lies entirely within one fold -- so no validation site is ever seen in training
    and a site term has literally zero information about held-out patients. This is a direct
    consequence of the split structure documented in Methods 2.9, and it is worth stating:
    the one clinical variable most strongly associated with outcome here (event rates run
    0.10 to 0.72 across sites) is unusable by construction.
  * Stage and grade are the variables that would matter most and are NOT in this file. They
    need a GDC clinical download. Until then this baseline is a LOWER BOUND on what clinical
    data achieves, and should be described that way.

So the baseline is age + sex, on the same folds with the same nested selection as every other
model here.
"""

import argparse
import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sksurv.linear_model import CoxPHSurvivalAnalysis
from sksurv.metrics import concordance_index_censored
from sksurv.util import Surv

warnings.filterwarnings("ignore")
SEED = 42
TCGA = Path(__file__).resolve().parents[1]


def cidx(e, t, p):
    return concordance_index_censored(e.astype(bool), t, p)[0]


def fit(Xtr, ttr, etr, Xva, a):
    m = CoxPHSurvivalAnalysis(alpha=a, n_iter=200)
    m.fit(Xtr, Surv.from_arrays(event=etr.astype(bool), time=ttr))
    return m.predict(Xva)


def select(X, t, e, grid, folds=5):
    kf = KFold(n_splits=folds, shuffle=True, random_state=SEED)
    best, bc = None, -np.inf
    for a in grid:
        cs = []
        for itr, iva in kf.split(X):
            try:
                p = fit(X[itr], t[itr], e[itr], X[iva], a)
                if np.all(np.isfinite(p)) and np.ptp(p) > 0:
                    cs.append(cidx(e[iva], t[iva], p))
            except Exception:
                pass
        if len(cs) >= folds - 1 and np.mean(cs) > bc:
            bc, best = float(np.mean(cs)), a
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clin", default=str(TCGA / "assets/raw_inputs/TCGA-BLCA/TCGA-BLCA.csv"))
    ap.add_argument("--labels", default=str(TCGA / "results/processed/TCGA-BLCA/labels.csv"))
    ap.add_argument("--splits", default=str(TCGA / "results/processed/TCGA-BLCA/data_splits.pkl"))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    clin = pd.read_csv(args.clin).drop_duplicates("case_id").set_index("case_id")
    clin.index = clin.index.astype(str)
    lab = pd.read_csv(args.labels).set_index("case_id"); lab.index = lab.index.astype(str)
    splits = pickle.load(open(args.splits, "rb"))["CV"]
    grid = list(np.logspace(-3, 3, 19))

    SETS = {"age": ["age"], "sex": ["is_female"], "age + sex": ["age", "is_female"]}
    rows = []
    for name, cols in SETS.items():
        vals = []
        for f in sorted(splits):
            tr = [p for p in splits[f]["Train"] if p in clin.index and p in lab.index]
            va = [p for p in splits[f]["Val"] if p in clin.index and p in lab.index]
            Xtr, Xva = clin.loc[tr, cols].values.astype(float), clin.loc[va, cols].values.astype(float)
            sc = StandardScaler().fit(Xtr)
            Xtr, Xva = sc.transform(Xtr), sc.transform(Xva)
            ttr, etr = lab.loc[tr, "survival_time"].values, lab.loc[tr, "event"].values
            tva, eva = lab.loc[va, "survival_time"].values, lab.loc[va, "event"].values
            a = select(Xtr, ttr, etr, grid)
            vals.append(cidx(eva, tva, fit(Xtr, ttr, etr, Xva, a)) if a else np.nan)
        mu = float(np.nanmean(vals)); se = float(np.nanstd(vals, ddof=1) / np.sqrt(len(vals)))
        print(f"  {name:12} {mu:.4f} +/- {se:.4f}   folds " + " ".join(f"{v:.3f}" for v in vals))
        rows.append({"predictors": name, "c_index": round(mu, 4), "se": round(se, 4),
                     "folds": ";".join(f"{v:.4f}" for v in vals), "n_vars": len(cols)})

    out = Path(args.out) / "tables" / "T18_clinical_baseline.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"\nwrote {out}")
    print("\n  for comparison, identical folds:")
    print("    expression, ridge Cox on 16 PCs      0.5972")
    print("    pathway scores, best resource        0.6280")
    print("    WSI mean pooling                     0.6037")
    print("    ProtoPathway image-only              0.6329")
    print("    ProtoPathway full                    0.6372   [lr 1e-5, superseded]")
    print("\n  NOTE: age + sex is a LOWER BOUND on clinical performance. Stage and grade,")
    print("  the variables that matter most in bladder cancer, are not in this file.")


if __name__ == "__main__":
    main()
