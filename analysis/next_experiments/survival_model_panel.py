#!/usr/bin/env python3
"""
What concordance does the TCGA-BLCA expression matrix support, across standard methods?

    python survival_model_panel.py --out ../../../Results

WHY A PANEL AND NOT A WINNER
----------------------------
The single-model version of this analysis was run three times with different estimators,
and the answer moved from 0.550 to 0.597. Reporting whichever scored highest would be a
garden-of-forking-paths result dressed up as a benchmark. So every model is reported,
including the ones that do badly, and the claim is about the RANGE the data supports
rather than about any one number.

Compared against, on the identical folds:

    ProtoPathway genes-only, our run    0.547
    ProtoPathway genes-only, published  0.604   (BLCA column, Table 2)
    MLP genes-only, published           0.638
    SNN genes-only, published           0.645
    ProtoPathway image-only, our run    0.633

One asymmetry matters when reading that list: every published number selects its
checkpoint on the fold it reports, whereas every model here selects hyperparameters by
inner cross-validation on training patients only. The published values are therefore
optimistically biased relative to these, and any gap in their favour is an overestimate.

MODELS
------
  pca16_ridge_cox   PCA to 16 components, ridge-penalised Cox. Low variance, appropriate
                    to 289 patients.
  coxnet_enet       Elastic-net Cox on the gene matrix directly. Included BECAUSE it is
                    unstable here -- train C ~0.97 against validation ~0.48 -- and that
                    instability is part of the answer.
  xgb_cox           Gradient-boosted trees, Cox partial likelihood. LightGBM has no
                    native Cox objective; XGBoost's survival:cox is the equivalent.
  xgb_cox_pca       The same boosting on the 16 principal components, to separate "trees
                    are the wrong model" from "5,000 correlated genes are too many".

XGBoost's survival:cox encodes censoring in the sign of the label: positive time for an
event, negative for a censored observation.
"""

import argparse
import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.decomposition import PCA
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sksurv.linear_model import CoxnetSurvivalAnalysis, CoxPHSurvivalAnalysis
from sksurv.metrics import concordance_index_censored
from sksurv.util import Surv

warnings.filterwarnings("ignore")
SEED = 42
TCGA = Path(__file__).resolve().parents[1]


def cidx(ev, t, pred):
    return concordance_index_censored(ev.astype(bool), t, pred)[0]


def prep(Xtr, Xva, n_genes, n_pcs=None):
    v = Xtr.var(axis=0)
    keep = np.argsort(v)[::-1][:n_genes]            # variance filter, TRAIN only
    Xtr, Xva = Xtr[:, keep], Xva[:, keep]
    sc = StandardScaler().fit(Xtr)
    Xtr, Xva = sc.transform(Xtr), sc.transform(Xva)
    if n_pcs:
        pca = PCA(n_components=min(n_pcs, Xtr.shape[0] - 1), random_state=SEED).fit(Xtr)
        Xtr, Xva = pca.transform(Xtr), pca.transform(Xva)
    return Xtr, Xva


def inner_select(Xtr, ttr, etr, fit_predict, grid, folds=5):
    """Pick a config by inner CV concordance on training patients only."""
    kf = KFold(n_splits=folds, shuffle=True, random_state=SEED)
    best, best_c = None, -np.inf
    for cfg in grid:
        cs = []
        for itr, iva in kf.split(Xtr):
            try:
                p = fit_predict(Xtr[itr], ttr[itr], etr[itr], Xtr[iva], cfg)
                if np.all(np.isfinite(p)) and np.ptp(p) > 0:
                    cs.append(cidx(etr[iva], ttr[iva], p))
            except Exception:
                pass
        if len(cs) >= folds - 1 and np.mean(cs) > best_c:
            best_c, best = float(np.mean(cs)), cfg
    return best


# --- models -----------------------------------------------------------------
def _cox_ridge(Xtr, ttr, etr, Xva, alpha):
    m = CoxPHSurvivalAnalysis(alpha=alpha, n_iter=200)
    m.fit(Xtr, Surv.from_arrays(event=etr.astype(bool), time=ttr))
    return m.predict(Xva)


def _coxnet(Xtr, ttr, etr, Xva, alpha):
    m = CoxnetSurvivalAnalysis(l1_ratio=0.5, alphas=[alpha], max_iter=100000, tol=1e-6)
    m.fit(Xtr, Surv.from_arrays(event=etr.astype(bool), time=ttr))
    return m.predict(Xva)


def _xgb(Xtr, ttr, etr, Xva, cfg):
    y = np.where(etr > 0.5, ttr, -ttr)              # negative time = censored
    d = xgb.DMatrix(Xtr, label=y)
    params = {"objective": "survival:cox", "eval_metric": "cox-nloglik",
              "eta": cfg["eta"], "max_depth": cfg["max_depth"],
              "subsample": 0.8, "colsample_bytree": cfg["colsample"],
              "min_child_weight": cfg["mcw"], "lambda": cfg["lam"],
              "seed": SEED, "nthread": 4, "verbosity": 0}
    bst = xgb.train(params, d, num_boost_round=cfg["rounds"])
    return bst.predict(xgb.DMatrix(Xva))


MODELS = {
    "pca16_ridge_cox": dict(n_genes=2000, n_pcs=16, fn=_cox_ridge,
                            grid=list(np.logspace(-3, 3, 25))),
    "coxnet_enet":     dict(n_genes=2000, n_pcs=None, fn=_coxnet,
                            grid=list(np.logspace(-2, 1, 15))),
    "xgb_cox":         dict(n_genes=2000, n_pcs=None, fn=_xgb,
                            grid=[dict(eta=e, max_depth=md, colsample=0.3, mcw=mcw,
                                       lam=5.0, rounds=r)
                                  for e in (0.03, 0.1) for md in (2, 3)
                                  for mcw in (5, 20) for r in (100, 300)]),
    "xgb_cox_pca":     dict(n_genes=2000, n_pcs=16, fn=_xgb,
                            grid=[dict(eta=e, max_depth=md, colsample=0.8, mcw=mcw,
                                       lam=5.0, rounds=r)
                                  for e in (0.03, 0.1) for md in (2, 3)
                                  for mcw in (5, 20) for r in (100, 300)]),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--expr", default=str(TCGA / "assets/raw_inputs/TCGA-BLCA/rna_clean.csv"))
    ap.add_argument("--labels", default=str(TCGA / "results/processed/TCGA-BLCA/labels.csv"))
    ap.add_argument("--splits", default=str(TCGA / "results/processed/TCGA-BLCA/data_splits.pkl"))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    expr = pd.read_csv(args.expr, index_col=0); expr.index = expr.index.astype(str)
    lab = pd.read_csv(args.labels).set_index("case_id"); lab.index = lab.index.astype(str)
    splits = pickle.load(open(args.splits, "rb"))["CV"]

    rows = []
    for name, spec in MODELS.items():
        vals, trs = [], []
        for fname in sorted(splits):
            tr = [p for p in splits[fname]["Train"] if p in expr.index and p in lab.index]
            va = [p for p in splits[fname]["Val"] if p in expr.index and p in lab.index]
            Xtr, Xva = prep(expr.loc[tr].values.astype(float),
                            expr.loc[va].values.astype(float),
                            spec["n_genes"], spec["n_pcs"])
            ttr, etr = lab.loc[tr, "survival_time"].values, lab.loc[tr, "event"].values
            tva, eva = lab.loc[va, "survival_time"].values, lab.loc[va, "event"].values
            cfg = inner_select(Xtr, ttr, etr, spec["fn"], spec["grid"])
            if cfg is None:
                vals.append(np.nan); continue
            vals.append(cidx(eva, tva, spec["fn"](Xtr, ttr, etr, Xva, cfg)))
            trs.append(cidx(etr, ttr, spec["fn"](Xtr, ttr, etr, Xtr, cfg)))
        ok = [v for v in vals if not np.isnan(v)]
        mean = float(np.mean(ok)); se = float(np.std(ok, ddof=1) / np.sqrt(len(ok)))
        tmean = float(np.mean(trs)) if trs else float("nan")
        print(f"  {name:18} val {mean:.4f} +/- {se:.4f}   train {tmean:.4f}   "
              f"folds {' '.join(f'{v:.3f}' for v in vals)}")
        rows.append({"model": name, "val_c_index": round(mean, 4), "se": round(se, 4),
                     "train_c_index": round(tmean, 4),
                     "folds": ";".join(f"{v:.4f}" for v in vals)})

    print("\n  reference, identical folds:")
    print("    ProtoPathway genes-only (our run)     0.5473")
    print("    ProtoPathway genes-only (published)   0.6040   [selects on scored fold]")
    print("    MLP genes-only (published)            0.6380   [selects on scored fold]")
    print("    ProtoPathway image-only (our run)     0.6329")

    out = Path(args.out) / "tables" / "T14_survival_model_panel.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
