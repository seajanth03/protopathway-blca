#!/usr/bin/env python3
"""
Two checks on the age baseline: is it winning for a trivial reason, and is it uniform?

    python endpoint_and_subtype.py --out ../../../Results

CHECK 1 -- ENDPOINT
Age alone reaches 0.6181 on overall survival, which nothing in this study significantly
beats. But TCGA-BLCA patients are elderly with heavy comorbidity, so OS contains substantial
non-cancer mortality that age predicts trivially. If that is what is happening, the age
baseline should WEAKEN on disease-specific survival while an imaging signal should not.
DSS has 113 events against OS's 156, so the comparison also costs power -- both effects push
in the same direction and are reported together.

CHECK 2 -- SUBTYPE
Bladder cancer is not one disease. The consensus luminal and basal-squamous subtypes differ
in biology, immune infiltration and prognosis, so an aggregate null could hide a real effect
in one subtype. This assigns a luminal-basal score from marker genes and reports performance
within each half.

    luminal markers present: GATA3, PPARG, XBP1
    basal markers present:   KRT5, CD44, COL17A1, DSC3, KRT1

CAVEATS, which are severe and must travel with any subtype result:
  * These are NOT the TCGA consensus subtype calls. The expression matrix is the
    Reactome+Hallmark gene space, so FOXA1, KRT20 and the uroplakins -- the canonical
    luminal markers -- are absent entirely. This is a crude proxy for the luminal-basal axis.
  * Splitting 359 patients in two leaves ~180 each, and 156 OS events become ~78 per group.
    Subgroup survival analysis at that size is badly underpowered and generates false
    positives readily.
  * Two subtypes x several models is a multiple-comparison problem with no correction applied.
This is exploratory. A subtype-specific effect found here is a hypothesis, not a result.
"""

import argparse
import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sksurv.linear_model import CoxPHSurvivalAnalysis
from sksurv.metrics import concordance_index_censored
from sksurv.util import Surv

warnings.filterwarnings("ignore")
SEED = 42
TCGA = Path(__file__).resolve().parents[1]
LUM = ["GATA3", "PPARG", "XBP1"]
BAS = ["KRT5", "CD44", "COL17A1", "DSC3", "KRT1"]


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


def cv_cindex(X, T, E, ids, splits, index_of, grid):
    vals = []
    for f in sorted(splits):
        tr = [p for p in splits[f]["Train"] if p in index_of]
        va = [p for p in splits[f]["Val"] if p in index_of]
        itr, iva = [index_of[p] for p in tr], [index_of[p] for p in va]
        sc = StandardScaler().fit(X[itr])
        a = select(sc.transform(X[itr]), T[itr], E[itr], grid)
        vals.append(cidx(E[iva], T[iva], fit(sc.transform(X[itr]), T[itr], E[itr],
                                             sc.transform(X[iva]), a)) if a else np.nan)
    return np.array(vals)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clin", default=str(TCGA / "assets/raw_inputs/TCGA-BLCA/TCGA-BLCA.csv"))
    ap.add_argument("--expr", default=str(TCGA / "assets/raw_inputs/TCGA-BLCA/rna_clean.csv"))
    ap.add_argument("--splits", default=str(TCGA / "results/processed/TCGA-BLCA/data_splits.pkl"))
    ap.add_argument("--run", default=None, help="a ProtoPathway run dir with evaluation/predictions_fold_*.csv")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    clin = pd.read_csv(args.clin).drop_duplicates("case_id").set_index("case_id")
    clin.index = clin.index.astype(str)
    expr = pd.read_csv(args.expr, index_col=0); expr.index = expr.index.astype(str)
    splits = pickle.load(open(args.splits, "rb"))["CV"]
    grid = list(np.logspace(-3, 3, 19))

    ids = [p for p in clin.index if p in expr.index]
    clin, expr = clin.loc[ids], expr.loc[ids]
    io = {p: i for i, p in enumerate(ids)}
    AGE = clin[["age"]].values.astype(float)

    # censorship = 1 - event, verified against labels.csv
    ENDPOINTS = {
        "OS":  (clin["survival_months"].values.astype(float), 1 - clin["censorship"].values),
        "DSS": (clin["survival_months_dss"].values.astype(float), 1 - clin["censorship_dss"].values),
        "PFI": (clin["survival_months_pfi"].values.astype(float), 1 - clin["censorship_pfi"].values),
    }

    rows = []
    print("CHECK 1 -- does age's advantage survive a cancer-specific endpoint?\n")
    for ep, (T, E) in ENDPOINTS.items():
        ok = np.isfinite(T) & np.isfinite(E)
        v = cv_cindex(AGE, np.where(ok, T, 1), E.astype(float), ids, splits, io, grid)
        print(f"  age, {ep:4}  {np.nanmean(v):.4f} +/- {np.nanstd(v, ddof=1)/np.sqrt(5):.4f}   "
              f"{int(np.nansum(E)):3d} events")
        rows.append({"analysis": "endpoint", "group": ep, "model": "age",
                     "c_index": round(float(np.nanmean(v)), 4), "n": int(ok.sum()),
                     "events": int(np.nansum(E)),
                     "folds": ";".join(f"{x:.4f}" for x in v)})

    # ---- subtype ----------------------------------------------------------
    lum = [g for g in LUM if g in expr.columns]
    bas = [g for g in BAS if g in expr.columns]
    Z = StandardScaler().fit_transform(expr.values.astype(float))
    Zd = pd.DataFrame(Z, index=expr.index, columns=expr.columns)
    score = Zd[lum].mean(1) - Zd[bas].mean(1)          # high = luminal-like
    grp = np.where(score.values > np.median(score.values), "luminal-like", "basal-like")
    print(f"\nCHECK 2 -- subtype. luminal score from {lum}, basal from {bas}")
    print(f"  split at the median: {(grp=='luminal-like').sum()} luminal-like, "
          f"{(grp=='basal-like').sum()} basal-like")

    T, E = ENDPOINTS["OS"]
    for g in ["luminal-like", "basal-like"]:
        sel = grp == g
        sub = [p for p, s in zip(ids, sel) if s]
        subio = {p: i for i, p in enumerate(sub)}
        subsplits = {f: {"Train": [p for p in splits[f]["Train"] if p in subio],
                         "Val": [p for p in splits[f]["Val"] if p in subio]} for f in splits}
        idx = [io[p] for p in sub]
        v = cv_cindex(AGE[idx], T[idx], E[idx].astype(float), sub, subsplits, subio, grid)
        print(f"  age, {g:13} {np.nanmean(v):.4f}   n={len(sub)}  events={int(E[idx].sum())}")
        rows.append({"analysis": "subtype", "group": g, "model": "age",
                     "c_index": round(float(np.nanmean(v)), 4), "n": len(sub),
                     "events": int(E[idx].sum()),
                     "folds": ";".join(f"{x:.4f}" for x in v)})

    # model risk scores by subtype, if a run was given
    if args.run:
        pr = pd.concat([pd.read_csv(f) for f in
                        sorted((Path(args.run) / "evaluation").glob("predictions_fold_*.csv"))],
                       ignore_index=True)
        pr["patient_id"] = pr["patient_id"].astype(str)
        pr = pr.set_index("patient_id")
        common = [p for p in ids if p in pr.index]
        gmap = dict(zip(ids, grp))
        print()
        for g in ["luminal-like", "basal-like"]:
            sub = [p for p in common if gmap[p] == g]
            c = cidx(pr.loc[sub, "event"].values, pr.loc[sub, "survival_time"].values,
                     pr.loc[sub, "risk_score"].values)
            print(f"  ProtoPathway full, {g:13} {c:.4f}   n={len(sub)}")
            rows.append({"analysis": "subtype", "group": g, "model": "protopathway_full",
                         "c_index": round(float(c), 4), "n": len(sub), "events": "", "folds": ""})

    out = Path(args.out) / "tables" / "T22_endpoint_and_subtype.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"\nwrote {out}")
    print("\nSubtype results are EXPLORATORY: a marker proxy rather than consensus calls, "
          "~180\npatients per group, and no multiplicity correction.")


if __name__ == "__main__":
    main()
