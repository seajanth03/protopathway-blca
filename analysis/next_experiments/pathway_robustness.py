#!/usr/bin/env python3
"""
Robustness of the central negative result, against its two most obvious objections.

    python pathway_robustness.py --out ../../../Results

THE CLAIM UNDER TEST
    Across 16 pathway resources, none outperformed size-matched random gene sets.

OBJECTION 1 -- "your random control is one draw"
T15 used a single random draw (seed 1234). If that draw happened to be lucky, the claim
collapses. Here the control is drawn N times and the resources are compared against the
DISTRIBUTION of random draws rather than against one of them. That also yields the natural
statistic: what fraction of random draws does a given resource beat?

OBJECTION 2 -- "your aggregation is a mean, so of course grouping looks like denoising"
T15 scored a pathway as the mean of its members' z-scores. A mean is the aggregation most
favourable to the denoising explanation, so a null under the mean is weak evidence about
pathways in general. This adds per-pathway PC1: the first principal component of the member
genes, fitted on training patients only. PC1 weights genes by their shared covariance rather
than equally, so if a pathway's members carry a coherent signal that a mean washes out, PC1
is where it should appear.

Both run on a representative subset of resources rather than all 16 -- the largest, the
smallest, the best performer, the ontology, and both controls -- because the question is
whether the conclusion is robust, not to re-rank everything.

Leakage discipline unchanged: z-scoring, PCA and hyperparameter selection are all fitted on
training patients only, inside each fold.
"""

import argparse
import ast
import glob
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sksurv.linear_model import CoxPHSurvivalAnalysis
from sksurv.metrics import concordance_index_censored
from sksurv.util import Surv

warnings.filterwarnings("ignore")
SEED = 42
N_PCS = 16
TCGA = Path(__file__).resolve().parents[1]
SUBSET = ["biocarta", "kegg_medicus", "reactome", "gobp", "hallmark", "c1_positional"]


def cidx(e, t, p):
    return concordance_index_censored(e.astype(bool), t, p)[0]


def load_sets(vocab_dir, gene_index, keep):
    """{resource: [list of gene-index arrays]}"""
    out = {}
    for f in sorted(glob.glob(str(Path(vocab_dir) / "*" / "pathways_base_*.csv"))):
        src = Path(f).parent.name
        if src not in keep:
            continue
        sets = []
        for gs in pd.read_csv(f)["genes"]:
            g = ast.literal_eval(gs) if isinstance(gs, str) else gs
            idx = [gene_index[x] for x in g if x in gene_index]
            if len(idx) >= 2:
                sets.append(np.array(idx))
        out[src] = sets
    return out


def score_mean(Xtr, Xva, sets):
    """Mean of member z-scores. No fitted parameters beyond the scaler."""
    return (np.column_stack([Xtr[:, s].mean(1) for s in sets]),
            np.column_stack([Xva[:, s].mean(1) for s in sets]))


def score_pc1(Xtr, Xva, sets):
    """First principal component per pathway, fitted on TRAIN only."""
    tr, va = [], []
    for s in sets:
        p = PCA(n_components=1, random_state=SEED).fit(Xtr[:, s])
        tr.append(p.transform(Xtr[:, s])[:, 0])
        va.append(p.transform(Xva[:, s])[:, 0])
    return np.column_stack(tr), np.column_stack(va)


def ridge(Xtr, ttr, etr, Xva, a):
    m = CoxPHSurvivalAnalysis(alpha=a, n_iter=200)
    m.fit(Xtr, Surv.from_arrays(event=etr.astype(bool), time=ttr))
    return m.predict(Xva)


GRID = list(np.logspace(-3, 3, 19))


def inner_select(X, t, e, folds=5):
    kf = KFold(n_splits=folds, shuffle=True, random_state=SEED)
    best, bc = None, -np.inf
    for a in GRID:
        cs = []
        for itr, iva in kf.split(X):
            try:
                p = ridge(X[itr], t[itr], e[itr], X[iva], a)
                if np.all(np.isfinite(p)) and np.ptp(p) > 0:
                    cs.append(cidx(e[iva], t[iva], p))
            except Exception:
                pass
        if len(cs) >= folds - 1 and np.mean(cs) > bc:
            bc, best = float(np.mean(cs)), a
    return best


def evaluate(sets_fn, splits, expr, lab, idx_all, scorer):
    """sets_fn(fold_index) -> list of gene-index arrays (lets random sets vary per seed)."""
    vals = []
    for k, fname in enumerate(sorted(splits)):
        tr = [p for p in splits[fname]["Train"] if p in expr.index and p in lab.index]
        va = [p for p in splits[fname]["Val"] if p in expr.index and p in lab.index]
        Xtr = StandardScaler().fit(expr.loc[tr].values.astype(float))
        A = Xtr.transform(expr.loc[tr].values.astype(float))
        B = Xtr.transform(expr.loc[va].values.astype(float))
        Ftr, Fva = scorer(A, B, sets_fn(k))
        if Ftr.shape[1] > N_PCS:
            p = PCA(n_components=N_PCS, random_state=SEED).fit(Ftr)
            Ftr, Fva = p.transform(Ftr), p.transform(Fva)
        ttr, etr = lab.loc[tr, "survival_time"].values, lab.loc[tr, "event"].values
        tva, eva = lab.loc[va, "survival_time"].values, lab.loc[va, "event"].values
        a = inner_select(Ftr, ttr, etr)
        vals.append(cidx(eva, tva, ridge(Ftr, ttr, etr, Fva, a)) if a else np.nan)
    return np.array(vals)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--expr", default=str(TCGA / "assets/raw_inputs/TCGA-BLCA/rna_clean.csv"))
    ap.add_argument("--labels", default=str(TCGA / "results/processed/TCGA-BLCA/labels.csv"))
    ap.add_argument("--splits", default=str(TCGA / "results/processed/TCGA-BLCA/data_splits.pkl"))
    ap.add_argument("--vocabs", default=str(TCGA / "assets/pathways_v2"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-random", type=int, default=5)
    args = ap.parse_args()

    import pickle
    expr = pd.read_csv(args.expr, index_col=0); expr.index = expr.index.astype(str)
    lab = pd.read_csv(args.labels).set_index("case_id"); lab.index = lab.index.astype(str)
    splits = pickle.load(open(args.splits, "rb"))["CV"]
    gi = {g: i for i, g in enumerate(expr.columns)}
    ng = len(gi)

    vocab = load_sets(args.vocabs, gi, set(SUBSET + ["reactome"]))
    ref_sizes = [len(s) for s in vocab["reactome"]]
    print(f"  resources: {', '.join(sorted(vocab))}")
    print(f"  random control: {args.n_random} independent draws, {len(ref_sizes)} sets each, "
          f"sizes matched to reactome\n")

    rows = []
    for agg_name, scorer in [("mean_z", score_mean), ("pc1", score_pc1)]:
        # random control: one draw per seed, held fixed across folds within a seed
        rand = []
        for s in range(args.n_random):
            rng = np.random.default_rng(1234 + s)
            sets = [rng.choice(ng, size=min(n, ng), replace=False) for n in ref_sizes]
            v = evaluate(lambda k, _s=sets: _s, splits, expr, lab, gi, scorer)
            rand.append(v)
            print(f"  [{agg_name}] random seed {1234+s}: {np.nanmean(v):.4f}")
        rand = np.array(rand)
        rmean = np.nanmean(rand, axis=1)
        print(f"  [{agg_name}] RANDOM CONTROL: {rmean.mean():.4f} +/- {rmean.std(ddof=1):.4f} "
              f"(range {rmean.min():.4f}-{rmean.max():.4f})\n")
        rows.append({"resource": "random_sets", "aggregation": agg_name,
                     "c_index": round(float(rmean.mean()), 4),
                     "sd_across_draws": round(float(rmean.std(ddof=1)), 4),
                     "n_draws": args.n_random, "beats_n_random_draws": ""})

        for name in SUBSET:
            if name not in vocab:
                continue
            v = evaluate(lambda k, _s=vocab[name]: _s, splits, expr, lab, gi, scorer)
            mu = float(np.nanmean(v))
            beats = int((mu > rmean).sum())
            print(f"  [{agg_name}] {name:15} {mu:.4f}   beats {beats}/{args.n_random} random draws")
            rows.append({"resource": name, "aggregation": agg_name, "c_index": round(mu, 4),
                         "sd_across_draws": "", "n_draws": "",
                         "beats_n_random_draws": f"{beats}/{args.n_random}"})
        print()

    out = Path(args.out) / "tables" / "T21_pathway_robustness.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
