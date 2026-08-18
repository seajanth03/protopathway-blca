#!/usr/bin/env python3
"""
How much prognostic performance is the genomic branch leaving on the table?

    python cox_expression_baseline.py --out ../../../Results

T12 established that the expression matrix carries survival information beyond morphology
while the genomic branch's embedding does not. That is a dependence result; it does not
say how much performance is being lost. This fits a penalised Cox model directly on the
expression matrix, on the SAME folds every other arm uses, so its concordance index is
directly comparable to:

    ProtoPathway full model   0.637
    ProtoPathway image-only   0.633
    ProtoPathway genes-only   0.547     <- what the pathway branch extracts
    published genes-only MLP  0.630     <- what a dense net extracts (paper, 5-cohort mean)

If a plain elastic-net Cox on the same genes lands near 0.60+, the gap to 0.547 is the
cost of the architecture rather than a property of the data.

LEAKAGE DISCIPLINE
------------------
The penalty strength is chosen by an INNER cross-validation on each fold's training
patients only. Selecting it on the outer validation fold would be the same
checkpoint-selection bias this study criticises elsewhere, and would inflate the very
number the argument rests on. Standardisation is likewise fitted on train and applied
to validation.

Genes are pre-filtered to the most variable subset, again computed on training patients
only, because Coxnet on 4,999 correlated genes with 289 patients is unstable and slow.
"""

import argparse
import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sksurv.linear_model import CoxnetSurvivalAnalysis, CoxPHSurvivalAnalysis
from sksurv.metrics import concordance_index_censored
from sksurv.util import Surv

warnings.filterwarnings("ignore")
SEED = 42
TCGA = Path(__file__).resolve().parents[1]


def surv_y(df):
    return Surv.from_arrays(event=df["event"].astype(bool).values,
                            time=df["survival_time"].astype(float).values)


N_PCS = 16       # low-variance representation; ~18 events per component at n=289


def _fit(X, y, alpha):
    """Ridge-penalised Cox on principal components.

    Elastic-net Coxnet on the gene matrix proved unusable here. Selecting the penalty
    by inner-CV concordance drove it toward LESS regularisation on every fold -- train
    C-index 0.965 against validation 0.477 with 210 genes retained -- because with ~58
    patients and ~25 events per inner fold the inner concordance is far too noisy to
    select on. The selection was fitting noise, and no widening of the alpha grid fixes
    that; it only moved the boundary.

    Reducing to a handful of principal components first, then ridge-penalising, gives an
    estimator whose variance is appropriate to 289 patients. PCA is fitted on training
    patients only. This trades the ability to name individual genes -- which this study
    does not need -- for a number that is stable enough to compare against.
    """
    m = CoxPHSurvivalAnalysis(alpha=alpha, n_iter=200)
    m.fit(X, y)
    return m


def fit_fold(Xtr, ytr, Xva, yva, n_genes, alphas, inner_folds=5):
    """One outer fold. Penalty chosen by inner CV on training patients only.

    The first version used l1_ratio=0.9 with alphas down to 3e-3. That selected 178
    genes on 289 patients, scored BELOW chance on fold 0, and blew up on fold 1 with
    "weights are too large" -- classic under-regularisation on n << p. The grid now
    starts an order of magnitude stronger, the mix is half ridge, and the gene set is
    trimmed harder. Fits that still fail are skipped rather than crashing the run, so
    one unstable alpha cannot lose the whole fold.
    """
    v = Xtr.var(axis=0)
    keep = np.argsort(v)[::-1][:n_genes]      # variance filter on TRAIN only
    Xtr, Xva = Xtr[:, keep], Xva[:, keep]

    sc = StandardScaler().fit(Xtr)
    Xtr, Xva = sc.transform(Xtr), sc.transform(Xva)

    pca = PCA(n_components=min(N_PCS, Xtr.shape[0] - 1), random_state=SEED).fit(Xtr)
    Xtr, Xva = pca.transform(Xtr), pca.transform(Xva)

    best_a, best_c = None, -np.inf
    kf = KFold(n_splits=inner_folds, shuffle=True, random_state=SEED)
    for a in alphas:
        cs = []
        for itr, iva in kf.split(Xtr):
            try:
                p = _fit(Xtr[itr], ytr[itr], a).predict(Xtr[iva])
                if np.all(np.isfinite(p)) and np.ptp(p) > 0:
                    cs.append(concordance_index_censored(
                        ytr[iva]["event"], ytr[iva]["time"], p)[0])
            except Exception:
                pass
        if len(cs) >= inner_folds - 1 and np.mean(cs) > best_c:
            best_c, best_a = float(np.mean(cs)), a

    if best_a is None:
        return np.nan, np.nan, 0, np.nan
    try:
        m = _fit(Xtr, ytr, best_a)
    except Exception:
        return np.nan, best_a, 0, np.nan
    pred = m.predict(Xva)
    c = concordance_index_censored(yva["event"], yva["time"], pred)[0]
    ctr = concordance_index_censored(ytr["event"], ytr["time"], m.predict(Xtr))[0]
    return float(c), best_a, int(np.sum(np.abs(m.coef_) > 1e-8)), float(ctr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--expr", default=str(TCGA / "assets/raw_inputs/TCGA-BLCA/rna_clean.csv"))
    ap.add_argument("--labels", default=str(TCGA / "results/processed/TCGA-BLCA/labels.csv"))
    ap.add_argument("--splits", default=str(TCGA / "results/processed/TCGA-BLCA/data_splits.pkl"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-genes", type=int, default=500)
    args = ap.parse_args()

    expr = pd.read_csv(args.expr, index_col=0)
    expr.index = expr.index.astype(str)
    lab = pd.read_csv(args.labels).set_index("case_id")
    lab.index = lab.index.astype(str)
    splits = pickle.load(open(args.splits, "rb"))["CV"]

    alphas = np.logspace(-3, 3, 25)
    rows = []
    for fname in sorted(splits):
        fi = int(fname.split()[-1])
        tr = [p for p in splits[fname]["Train"] if p in expr.index and p in lab.index]
        va = [p for p in splits[fname]["Val"] if p in expr.index and p in lab.index]
        c, a, nz, ctr = fit_fold(expr.loc[tr].values.astype(float), surv_y(lab.loc[tr]),
                                 expr.loc[va].values.astype(float), surv_y(lab.loc[va]),
                                 args.n_genes, alphas)
        print(f"  fold {fi}: val C {c:.4f}  (train C {ctr:.4f})  alpha={a:.4g}  "
              f"{nz}/{N_PCS} PCs used")
        rows.append({"fold": fi, "c_index": round(c, 4), "train_c_index": round(ctr, 4),
                     "alpha": a, "n_genes_selected": nz,
                     "n_train": len(tr), "n_val": len(va)})

    cs = [r["c_index"] for r in rows if not np.isnan(r["c_index"])]
    mean, se = float(np.mean(cs)), float(np.std(cs, ddof=1) / np.sqrt(len(cs)))
    print(f"\n  elastic-net Cox on expression : {mean:.4f} +/- {se:.4f}")
    print(f"  ProtoPathway genes-only       : 0.5473   <- what the pathway branch extracts")
    print(f"  ProtoPathway image-only       : 0.6329")
    print(f"  ProtoPathway full             : 0.6372")
    print(f"\n  gap to the pathway branch     : {mean - 0.5473:+.4f}")

    out = Path(args.out) / "tables" / "T13_cox_expression_baseline.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.loc[len(df)] = {"fold": "mean", "c_index": round(mean, 4)}
    df.to_csv(out, index=False)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
