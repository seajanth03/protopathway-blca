#!/usr/bin/env python3
"""
Molecular subtypes of bladder cancer: can histology see them?

    python molecular_subtypes.py --out ../../../Results

THE QUESTION WORTH ASKING
Most of this study is negative. This is the one place a strong positive result is plausible,
and it is not circular.

Consensus MIBC classes (Kamoun et al. 2020) are defined FROM EXPRESSION. Predicting them
from expression is therefore circular and only a sanity check. Predicting them from
HISTOLOGY is not: it asks whether the morphology a pathologist sees encodes the molecular
class, and whether the UNI2-h features carry that. Basal/squamous tumours are squamoid and
immune-infiltrated; stroma-rich tumours are defined by their microenvironment; luminal
papillary tumours have papillary architecture. If mean-pooled patch features recover these
classes, the image branch is demonstrably capturing real biology -- which sharpens every
negative result elsewhere, because it shows the imaging side is not simply failing to learn.

WHAT IS COMPUTED
  1. Signature scores for six consensus classes, from markers present in this matrix.
  2. A class per patient by argmax of the scores.
  3. Are the classes prognostically distinct? (validates the assignment)
  4. Can mean-pooled UNI2-h features predict the class, cross-validated on the same folds?
     Compared against the gene embedding, which should succeed trivially, and against the
     majority-class rate.

CAVEATS
  * This is signature-score calling, NOT the consensusMIBC classifier. The matrix is the
    Reactome+Hallmark gene space and lacks KRT20, the uroplakins, TBX2/3 and KRT6/14, so
    LumP is the weakest-covered class (4/10 markers) and Ba/Sq is missing its keratins.
  * argmax over unequally-sized signatures biases toward classes with more markers present;
    scores are standardised across patients before comparison to reduce this.
  * Classes will be imbalanced and some may be too small to evaluate.
Treat the class labels as an approximate axis, not as clinical subtype calls.
"""

import argparse
import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sksurv.metrics import concordance_index_censored

warnings.filterwarnings("ignore")
SEED = 42
TCGA = Path(__file__).resolve().parents[1]

PANELS = {
    "LumP":        ["FGFR3", "PPARG", "GATA3", "SHH"],
    "LumU":        ["PPARG", "E2F3", "ERBB2", "CCNE1", "MDM2"],
    "Stroma-rich": ["ACTA2", "COL1A1", "COL1A2", "FN1", "PDGFRB", "VIM", "ZEB1", "SPARC"],
    "Ba/Sq":       ["KRT5", "CD44", "COL17A1", "DSC3", "TP63", "EGFR", "KRT1"],
    "NE-like":     ["NCAM1", "CHGA", "ENO2", "TUBB2B", "INSM1"],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--expr", default=str(TCGA / "assets/raw_inputs/TCGA-BLCA/rna_clean.csv"))
    ap.add_argument("--clin", default=str(TCGA / "assets/raw_inputs/TCGA-BLCA/TCGA-BLCA.csv"))
    ap.add_argument("--splits", default=str(TCGA / "results/processed/TCGA-BLCA/data_splits.pkl"))
    ap.add_argument("--wsi-cache", default="C:/Users/gonli/pp/wsi_pooled.npz")
    ap.add_argument("--emb", default=None, help="F6_embeddings.npz, for the gene-side sanity check")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    expr = pd.read_csv(args.expr, index_col=0); expr.index = expr.index.astype(str)
    clin = pd.read_csv(args.clin).drop_duplicates("case_id").set_index("case_id")
    clin.index = clin.index.astype(str)
    splits = pickle.load(open(args.splits, "rb"))["CV"]

    Z = pd.DataFrame(StandardScaler().fit_transform(expr.values.astype(float)),
                     index=expr.index, columns=expr.columns)
    scores = {}
    for name, genes in PANELS.items():
        have = [g for g in genes if g in Z.columns]
        s = Z[have].mean(1)
        scores[name] = (s - s.mean()) / s.std()          # standardise so argmax is comparable
        print(f"  {name:12} {len(have)}/{len(genes)} markers")
    S = pd.DataFrame(scores)
    cls = S.idxmax(axis=1)
    # the expression matrix carries one patient absent from the clinical file
    cls = cls[cls.index.isin(clin.index)]
    print(f"\n  class assignment ({len(cls)} patients):")
    for k, v in cls.value_counts().items():
        print(f"    {k:12} {v:4}  ({100*v/len(cls):.1f}%)")

    # --- are the classes prognostically distinct? --------------------------
    T = clin.loc[cls.index, "survival_months"].values.astype(float)
    E = (1 - clin.loc[cls.index, "censorship"]).values.astype(float)
    print("\n  event rate and median survival by class:")
    rows = []
    for k in S.columns:
        sel = (cls == k).values
        if sel.sum() < 10:
            continue
        print(f"    {k:12} n={sel.sum():3}  events={int(E[sel].sum()):3}  "
              f"event rate={E[sel].mean():.2f}  median OS={np.median(T[sel]):.1f} mo")
        rows.append({"analysis": "class_prognosis", "group": k, "n": int(sel.sum()),
                     "events": int(E[sel].sum()), "event_rate": round(float(E[sel].mean()), 3),
                     "median_os_months": round(float(np.median(T[sel])), 1)})

    # --- THE TEST: can histology predict the molecular class? --------------
    d = np.load(args.wsi_cache, allow_pickle=True)
    wpid = d["patient_id"].astype(str); W = d["mean"]
    widx = {p: i for i, p in enumerate(wpid)}
    common = [p for p in cls.index if p in widx]
    y = cls.loc[common].values
    Xw = W[[widx[p] for p in common]]

    keep = pd.Series(y).value_counts()
    keep = set(keep[keep >= 20].index)                    # classes too small to learn
    m = np.array([v in keep for v in y])
    common = [p for p, k in zip(common, m) if k]; y = y[m]; Xw = Xw[m]
    print(f"\n  histology -> class: {len(common)} patients, classes {sorted(set(y))}")

    def cv_acc(X, y, ids):
        preds = np.empty(len(y), dtype=object)
        io = {p: i for i, p in enumerate(ids)}
        for f in sorted(splits):
            tr = [io[p] for p in splits[f]["Train"] if p in io]
            va = [io[p] for p in splits[f]["Val"] if p in io]
            if not va:
                continue
            sc = StandardScaler().fit(X[tr])
            clf = LogisticRegression(max_iter=3000, C=0.05, random_state=SEED)
            clf.fit(sc.transform(X[tr]), y[tr])
            preds[va] = clf.predict(sc.transform(X[va]))
        ok = preds != None                                 # noqa: E711
        return float((preds[ok] == y[ok]).mean()), preds, ok

    maj = pd.Series(y).value_counts(normalize=True).iloc[0]
    acc, preds, ok = cv_acc(Xw, y, common)
    print(f"    accuracy {acc:.3f}   majority-class baseline {maj:.3f}   "
          f"lift {acc - maj:+.3f}")
    rows.append({"analysis": "histology_predicts_class", "group": "all", "n": len(y),
                 "events": "", "event_rate": round(acc, 4), "median_os_months": round(maj, 4)})
    print("    per class:")
    for k in sorted(set(y)):
        sel = (y == k) & ok
        if sel.sum():
            print(f"      {k:12} recall {(preds[sel] == k).mean():.3f}  (n={sel.sum()})")
            rows.append({"analysis": "histology_recall", "group": k, "n": int(sel.sum()),
                         "events": "", "event_rate": round(float((preds[sel] == k).mean()), 3),
                         "median_os_months": ""})

    # sanity check: the gene embedding should manage this trivially, since the classes
    # were defined from expression in the first place
    if args.emb and Path(args.emb).exists():
        e = np.load(args.emb, allow_pickle=True)
        epid = e["patient_id"].astype(str); eidx = {p: i for i, p in enumerate(epid)}
        sub = [p for p in common if p in eidx]
        if sub:
            ys = cls.loc[sub].values
            Xg = e["gene"][[eidx[p] for p in sub]]
            a2, _, _ = cv_acc(Xg, ys, sub)
            print(f"\n  gene embedding -> class: accuracy {a2:.3f}  (circular; classes are "
                  f"defined from expression)")
            rows.append({"analysis": "gene_embedding_predicts_class", "group": "all",
                         "n": len(sub), "events": "", "event_rate": round(a2, 4),
                         "median_os_months": ""})

    out = Path(args.out) / "tables" / "T23_molecular_subtypes.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    cls.rename("class").to_frame().to_csv(Path(args.out) / "tables" / "T23b_class_assignment.csv")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
