#!/usr/bin/env python3
"""
Is the pooled pathway null a mixture artefact?

    python subtype_pathways.py --out ../../../Results

THE HYPOTHESIS
Muscle-invasive bladder cancer is not one disease. The consensus classes have different
drivers: FGFR3 and luminal differentiation in LumP, interferon/immune and keratinisation in
Ba/Sq, TGF-beta and ECM in stroma-rich, E2F and DNA damage in LumU. A pathway that is
strongly prognostic in a third of patients and irrelevant in the rest will average toward
nothing in a model fitted across all of them.

If that is what happened, the finding that no pathway resource beats random gene sets says
something about POOLING, not about pathway biology. It is a different explanation from the
denoising account and it makes a different prediction:

    pooled      few pathways associate with survival; resources do not beat random
    per-subtype more pathways associate, and the TOP pathways differ between subtypes

WHAT IS COMPUTED
  1. Univariate association of every pathway score with survival, pooled and within each
     class, as |C-index - 0.5|.
  2. How many pathways clear a threshold pooled vs per class -- with a PERMUTATION-derived
     threshold per group, because smaller groups produce larger |C - 0.5| by chance and a
     fixed cutoff would manufacture the result the hypothesis predicts.
  3. The top pathways per class, to see whether they differ and whether they match the
     known biology of each class.

POWER WARNING, which is the reason for the permutation calibration
Splitting 359 patients into five classes leaves 39-104 each, with 18-42 events. Univariate
survival screening at that size is extremely noisy. The permutation null makes the counts
comparable across groups of different size; it does not create power that is not there.
Anything here is a hypothesis for a properly powered cohort, not a result.
"""

import argparse
import ast
import glob
import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sksurv.metrics import concordance_index_censored

warnings.filterwarnings("ignore")
SEED = 42
TCGA = Path(__file__).resolve().parents[1]


def uni_c(x, t, e):
    try:
        return concordance_index_censored(e.astype(bool), t, x)[0]
    except Exception:
        return np.nan


def screen(F, names, t, e, n_perm, rng):
    """|C-0.5| per pathway, plus the 95th percentile of a permutation null for this group."""
    obs = np.array([abs(uni_c(F[:, j], t, e) - 0.5) for j in range(F.shape[1])])
    null = []
    for _ in range(n_perm):
        p = rng.permutation(len(t))
        j = rng.integers(0, F.shape[1])
        null.append(abs(uni_c(F[:, j], t[p], e[p]) - 0.5))
    return obs, float(np.percentile(null, 95))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--expr", default=str(TCGA / "assets/raw_inputs/TCGA-BLCA/rna_clean.csv"))
    ap.add_argument("--clin", default=str(TCGA / "assets/raw_inputs/TCGA-BLCA/TCGA-BLCA.csv"))
    ap.add_argument("--classes", required=True, help="T23b_class_assignment.csv")
    ap.add_argument("--vocab", default=None, help="pathways_base_*.csv; default reactome")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-perm", type=int, default=2000)
    args = ap.parse_args()

    vocab = args.vocab or str(TCGA / "assets/pathways_v2/reactome/pathways_base_reactome_g3-200_j100.csv")
    expr = pd.read_csv(args.expr, index_col=0); expr.index = expr.index.astype(str)
    clin = pd.read_csv(args.clin).drop_duplicates("case_id").set_index("case_id")
    clin.index = clin.index.astype(str)
    cls = pd.read_csv(args.classes, index_col=0).iloc[:, 0]
    cls.index = cls.index.astype(str)

    ids = [p for p in cls.index if p in expr.index and p in clin.index]
    expr, cls = expr.loc[ids], cls.loc[ids]
    T = clin.loc[ids, "survival_months"].values.astype(float)
    E = (1 - clin.loc[ids, "censorship"]).values.astype(float)

    # pathway scores: mean of z-scored members. No CV here -- this is a descriptive screen,
    # not a predictive estimate, so there is no held-out set to leak into.
    Z = StandardScaler().fit_transform(expr.values.astype(float))
    gi = {g: i for i, g in enumerate(expr.columns)}
    pw = pd.read_csv(vocab)
    sets, names = [], []
    for pid, gs in zip(pw["pathway_id"], pw["genes"]):
        g = ast.literal_eval(gs) if isinstance(gs, str) else gs
        idx = [gi[x] for x in g if x in gi]
        if len(idx) >= 2:
            sets.append(idx); names.append(pid)
    F = np.column_stack([Z[:, s].mean(1) for s in sets])
    print(f"  {F.shape[1]} pathways x {F.shape[0]} patients   ({Path(vocab).parent.name})\n")

    rng = np.random.default_rng(SEED)
    rows, tops = [], {}

    # =====================================================================
    # PART A -- IS SUBTYPE A CONFOUNDER?
    #
    # A pathway score is largely a subtype call: "luminal differentiation" and "LumP" are
    # close to the same quantity. If subtype drives both the scores and survival, then the
    # pathway-survival association is spurious -- and random gene sets, being averages over
    # correlated genes, would be subtype proxies too. That would explain why curated and
    # random resources performed identically: both measuring the same latent variable.
    #
    # Cross-validated on the shipped folds so the numbers are comparable to every other
    # C-index in this study.
    # =====================================================================
    from sklearn.decomposition import PCA
    from sklearn.model_selection import KFold
    from sksurv.linear_model import CoxPHSurvivalAnalysis
    from sksurv.util import Surv

    splits = pickle.load(open(str(TCGA / "results/processed/TCGA-BLCA/data_splits.pkl"), "rb"))["CV"]
    io = {p: i for i, p in enumerate(ids)}
    D = pd.get_dummies(cls).values.astype(float)          # subtype dummies
    GRID = list(np.logspace(-3, 3, 19))

    def cv(X):
        vals = []
        for f in sorted(splits):
            tr = [io[p] for p in splits[f]["Train"] if p in io]
            va = [io[p] for p in splits[f]["Val"] if p in io]
            if not va:
                continue
            sc = StandardScaler().fit(X[tr]); A, B = sc.transform(X[tr]), sc.transform(X[va])
            if A.shape[1] > 16:
                pc = PCA(n_components=16, random_state=SEED).fit(A)
                A, B = pc.transform(A), pc.transform(B)
            best, bc = None, -np.inf
            for a in GRID:
                kf = KFold(5, shuffle=True, random_state=SEED)
                cs = []
                for i2, v2 in kf.split(A):
                    try:
                        m = CoxPHSurvivalAnalysis(alpha=a, n_iter=200)
                        m.fit(A[i2], Surv.from_arrays(event=E[tr][i2].astype(bool), time=T[tr][i2]))
                        cs.append(uni_c(m.predict(A[v2]), T[tr][v2], E[tr][v2]))
                    except Exception:
                        pass
                if len(cs) >= 4 and np.nanmean(cs) > bc:
                    bc, best = float(np.nanmean(cs)), a
            if best is None:
                vals.append(np.nan); continue
            m = CoxPHSurvivalAnalysis(alpha=best, n_iter=200)
            m.fit(A, Surv.from_arrays(event=E[tr].astype(bool), time=T[tr]))
            vals.append(uni_c(m.predict(B), T[va], E[va]))
        return float(np.nanmean(vals))

    print("  PART A -- is subtype a confounder?\n")
    c_sub = cv(D)
    c_pw = cv(F)
    c_both = cv(np.hstack([F, D]))
    rand_sets = [rng.choice(len(gi), size=len(s), replace=False) for s in sets]
    R = np.column_stack([Z[:, s].mean(1) for s in rand_sets])
    c_rand = cv(R)
    c_rand_sub = cv(np.hstack([R, D]))
    for lab, v in [("subtype alone", c_sub), ("pathway scores alone", c_pw),
                   ("pathway + subtype", c_both), ("random sets alone", c_rand),
                   ("random + subtype", c_rand_sub)]:
        print(f"    {lab:24} {v:.4f}")
        rows.append({"group": "A:" + lab, "n": len(ids), "events": int(E.sum()),
                     "perm_threshold": "", "n_pathways_above": "", "pct_above": round(v, 4)})
    print(f"\n    pathway adds beyond subtype: {c_both - c_sub:+.4f}")
    print(f"    subtype adds beyond pathway: {c_both - c_pw:+.4f}")
    print(f"    random  adds beyond subtype: {c_rand_sub - c_sub:+.4f}")
    print(f"    -> if the first is ~0, the pathway signal IS subtype signal.\n")

    print("  PART B -- effect modification: do different pathways matter in different classes?\n")

    obs, thr = screen(F, names, T, E, args.n_perm, rng)
    n_pool = int((obs > thr).sum())
    print(f"  POOLED       n=359  events={int(E.sum()):3}  threshold |C-0.5|>{thr:.3f}  "
          f"pathways above: {n_pool:4} ({100*n_pool/len(names):.1f}%)")
    tops["POOLED"] = [names[i] for i in np.argsort(-obs)[:8]]
    rows.append({"group": "POOLED", "n": len(T), "events": int(E.sum()),
                 "perm_threshold": round(thr, 4), "n_pathways_above": n_pool,
                 "pct_above": round(100 * n_pool / len(names), 2)})

    for k in sorted(cls.unique()):
        sel = (cls == k).values
        if sel.sum() < 30:
            print(f"  {k:12} n={sel.sum()} -- too small, skipped"); continue
        o, th = screen(F[sel], names, T[sel], E[sel], args.n_perm, rng)
        n_k = int((o > th).sum())
        print(f"  {k:12} n={sel.sum():3}  events={int(E[sel].sum()):3}  "
              f"threshold |C-0.5|>{th:.3f}  pathways above: {n_k:4} ({100*n_k/len(names):.1f}%)")
        tops[k] = [names[i] for i in np.argsort(-o)[:8]]
        rows.append({"group": k, "n": int(sel.sum()), "events": int(E[sel].sum()),
                     "perm_threshold": round(th, 4), "n_pathways_above": n_k,
                     "pct_above": round(100 * n_k / len(names), 2)})

    print("\n  top pathways by group (do they differ, and do they match the class biology?)")
    for k, v in tops.items():
        print(f"\n    {k}")
        for p in v[:5]:
            print(f"      {p[:88]}")

    # overlap between each class's top-100 and the pooled top-100
    print("\n  overlap of top-100 pathways with the pooled top-100:")
    pool_top = set(np.argsort(-obs)[:100])
    for k in tops:
        if k == "POOLED":
            continue
        sel = (cls == k).values
        o, _ = screen(F[sel], names, T[sel], E[sel], 1, rng)
        ov = len(pool_top & set(np.argsort(-o)[:100]))
        print(f"    {k:12} {ov:3}/100 shared")
        rows.append({"group": k + " (top100 overlap w pooled)", "n": "", "events": "",
                     "perm_threshold": "", "n_pathways_above": ov, "pct_above": ""})

    out = Path(args.out) / "tables" / "T24_subtype_pathways.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    pd.DataFrame({k: pd.Series(v) for k, v in tops.items()}).to_csv(
        Path(args.out) / "tables" / "T24b_top_pathways_by_subtype.csv", index=False)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
