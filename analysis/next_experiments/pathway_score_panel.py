#!/usr/bin/env python3
"""
Does pathway aggregation help, and does the resource matter?
Asked of the data directly, with no GNN in the way.

    python pathway_score_panel.py --out ../../../Results

THE DESIGN
----------
The planned experiment was to retrain ProtoPathway once per pathway vocabulary and
compare concordance. That is ~56 h of GPU and, worse, uninterpretable: the
branch consuming the vocabulary cannot fit its own training data, so a null across
resources would say nothing about the resources.

This asks the same question of the data. For each vocabulary, genes are aggregated into
pathway scores and a standard survival model is fitted on those scores, on the same folds
every other arm uses. The comparators are:

    raw genes           does pathway aggregation beat using the genes directly?
    C1 positional       cytobands: real gene sets, zero pathway biology. If a curated
                        ontology cannot beat grouping genes by chromosomal address, the
                        biology in the ontology is not what is doing the work.
    random gene sets    size- and count-matched to Reactome, redrawn per fold.

With 16 vocabularies the result is not 120 pairwise contrasts -- which this design could
never power -- but a spread across a design space, which can then be regressed on graph
properties (pathway count, gene coverage, median set size, redundancy).

LEAKAGE
-------
Pathway scoring is a z-score followed by a within-set mean, and the z-score is fitted on
TRAINING patients only, inside each fold. Scoring the whole cohort once before splitting
would leak the validation patients' expression into every fold's features. Hyperparameters
are chosen by inner CV on training patients, as elsewhere.

A pathway score here is the mean of its member genes' z-scores -- the simplest defensible
aggregation. ssGSEA or a per-pathway first principal component would be reasonable
alternatives; the mean is used because it has no fitted parameters and so cannot itself
leak or overfit.
"""

import argparse
import ast
import glob
import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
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


def cidx(ev, t, p):
    return concordance_index_censored(ev.astype(bool), t, p)[0]


def load_vocabs(vocab_dir, gene_index):
    """Membership matrix per vocabulary: [n_genes x n_pathways], column-normalised so a
    matrix product with z-scored expression gives the mean z per pathway."""
    # Read the CSVs, not the pickles. build_pathways.py runs under the system python
    # (pandas 3.0.5) while the survival stack lives in the venv (pandas 2.2.3), and a
    # DataFrame pickled by one raises StringDtype.__init__() errors in the other.
    out = {}
    for csvf in sorted(glob.glob(str(Path(vocab_dir) / "*" / "pathways_base_*.csv"))):
        df = pd.read_csv(csvf)
        src = str(df["source"].iloc[0]) if "source" in df else Path(csvf).parent.name
        src = Path(csvf).parent.name
        cols = []
        for gs in df["genes"]:
            genes = ast.literal_eval(gs) if isinstance(gs, str) else gs
            idx = [gene_index[g] for g in genes if g in gene_index]
            if len(idx) >= 2:                      # repo's min_genes_present
                cols.append(idx)
        if not cols:
            continue
        M = np.zeros((len(gene_index), len(cols)), dtype=np.float32)
        for j, idx in enumerate(cols):
            M[idx, j] = 1.0 / len(idx)
        out[src] = M
    return out


def random_sets(n_genes, n_sets, sizes, rng):
    M = np.zeros((n_genes, n_sets), dtype=np.float32)
    for j in range(n_sets):
        idx = rng.choice(n_genes, size=min(sizes[j], n_genes), replace=False)
        M[idx, j] = 1.0 / len(idx)
    return M


def _ridge(Xtr, ttr, etr, Xva, alpha):
    m = CoxPHSurvivalAnalysis(alpha=alpha, n_iter=200)
    m.fit(Xtr, Surv.from_arrays(event=etr.astype(bool), time=ttr))
    return m.predict(Xva)


def _xgb(Xtr, ttr, etr, Xva, cfg):
    y = np.where(etr > 0.5, ttr, -ttr)
    p = {"objective": "survival:cox", "eta": cfg["eta"], "max_depth": cfg["max_depth"],
         "subsample": 0.8, "colsample_bytree": cfg["colsample"], "min_child_weight": cfg["mcw"],
         "lambda": 5.0, "seed": SEED, "nthread": 4, "verbosity": 0}
    bst = xgb.train(p, xgb.DMatrix(Xtr, label=y), num_boost_round=cfg["rounds"])
    return bst.predict(xgb.DMatrix(Xva))


RIDGE_GRID = list(np.logspace(-3, 3, 19))
XGB_GRID = [dict(eta=e, max_depth=md, colsample=0.5, mcw=mcw, rounds=r)
            for e in (0.05,) for md in (2, 3) for mcw in (5, 20) for r in (200,)]


def inner_select(X, t, e, fn, grid, folds=5):
    kf = KFold(n_splits=folds, shuffle=True, random_state=SEED)
    best, bc = None, -np.inf
    for cfg in grid:
        cs = []
        for itr, iva in kf.split(X):
            try:
                p = fn(X[itr], t[itr], e[itr], X[iva], cfg)
                if np.all(np.isfinite(p)) and np.ptp(p) > 0:
                    cs.append(cidx(e[iva], t[iva], p))
            except Exception:
                pass
        if len(cs) >= folds - 1 and np.mean(cs) > bc:
            bc, best = float(np.mean(cs)), cfg
    return best


def evaluate(name, make_features, splits, expr, lab, models):
    """make_features(Xtr_raw, Xva_raw, rng) -> (Xtr, Xva) already scored."""
    res = {}
    for mname, (fn, grid, use_pca) in models.items():
        vals = []
        for k, fname in enumerate(sorted(splits)):
            tr = [p for p in splits[fname]["Train"] if p in expr.index and p in lab.index]
            va = [p for p in splits[fname]["Val"] if p in expr.index and p in lab.index]
            rng = np.random.default_rng(SEED + k)
            Xtr, Xva = make_features(expr.loc[tr].values.astype(float),
                                     expr.loc[va].values.astype(float), rng)
            if use_pca and Xtr.shape[1] > N_PCS:
                pca = PCA(n_components=N_PCS, random_state=SEED).fit(Xtr)
                Xtr, Xva = pca.transform(Xtr), pca.transform(Xva)
            ttr, etr = lab.loc[tr, "survival_time"].values, lab.loc[tr, "event"].values
            tva, eva = lab.loc[va, "survival_time"].values, lab.loc[va, "event"].values
            cfg = inner_select(Xtr, ttr, etr, fn, grid)
            vals.append(cidx(eva, tva, fn(Xtr, ttr, etr, Xva, cfg)) if cfg else np.nan)
        ok = [v for v in vals if not np.isnan(v)]
        res[mname] = (float(np.mean(ok)), float(np.std(ok, ddof=1) / np.sqrt(len(ok))), vals)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--expr", default=str(TCGA / "assets/raw_inputs/TCGA-BLCA/rna_clean.csv"))
    ap.add_argument("--labels", default=str(TCGA / "results/processed/TCGA-BLCA/labels.csv"))
    ap.add_argument("--splits", default=str(TCGA / "results/processed/TCGA-BLCA/data_splits.pkl"))
    ap.add_argument("--vocabs", default=str(TCGA / "assets/pathways_v2"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--skip-xgb", action="store_true")
    args = ap.parse_args()

    expr = pd.read_csv(args.expr, index_col=0); expr.index = expr.index.astype(str)
    lab = pd.read_csv(args.labels).set_index("case_id"); lab.index = lab.index.astype(str)
    splits = pickle.load(open(args.splits, "rb"))["CV"]
    gene_index = {g: i for i, g in enumerate(expr.columns)}

    vocabs = load_vocabs(args.vocabs, gene_index)
    print(f"{len(vocabs)} vocabularies: "
          + ", ".join(f"{k}({v.shape[1]})" for k, v in sorted(vocabs.items())) + "\n")

    models = {"ridge_cox_pca": (_ridge, RIDGE_GRID, True)}
    if not args.skip_xgb:
        models["xgb_cox"] = (_xgb, XGB_GRID, False)

    def scorer(M):
        def f(Xtr_raw, Xva_raw, rng):
            sc = StandardScaler().fit(Xtr_raw)          # z-score on TRAIN only
            return sc.transform(Xtr_raw) @ M, sc.transform(Xva_raw) @ M
        return f

    def raw(Xtr_raw, Xva_raw, rng):
        v = Xtr_raw.var(axis=0)
        keep = np.argsort(v)[::-1][:2000]
        sc = StandardScaler().fit(Xtr_raw[:, keep])
        return sc.transform(Xtr_raw[:, keep]), sc.transform(Xva_raw[:, keep])

    react = vocabs.get("reactome")
    n_sets = react.shape[1] if react is not None else 600
    sizes = [max(2, int(round(1 / M))) for M in
             (react[react[:, j] > 0, j][0] for j in range(n_sets))] if react is not None \
        else [20] * n_sets

    def rand_sets(Xtr_raw, Xva_raw, rng):
        M = random_sets(Xtr_raw.shape[1], n_sets, sizes, rng)
        sc = StandardScaler().fit(Xtr_raw)
        return sc.transform(Xtr_raw) @ M, sc.transform(Xva_raw) @ M

    jobs = [("raw_genes", raw), ("random_sets", rand_sets)]
    jobs += [(k, scorer(M)) for k, M in sorted(vocabs.items())]

    rows = []
    for name, fmaker in jobs:
        r = evaluate(name, fmaker, splits, expr, lab, models)
        npw = vocabs[name].shape[1] if name in vocabs else (n_sets if name == "random_sets" else 2000)
        line = f"  {name:16} n={npw:5}"
        row = {"resource": name, "n_features": npw}
        for mname, (mu, se, vals) in r.items():
            line += f"   {mname} {mu:.4f}+/-{se:.4f}"
            row[f"{mname}_c"] = round(mu, 4); row[f"{mname}_se"] = round(se, 4)
            row[f"{mname}_folds"] = ";".join(f"{v:.4f}" for v in vals)
        print(line)
        rows.append(row)

    out = Path(args.out) / "tables" / "T15_pathway_score_panel.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).sort_values("ridge_cox_pca_c", ascending=False).to_csv(out, index=False)
    print(f"\nwrote {out}")
    print("\nReference on identical folds: ProtoPathway genes-only 0.5473 (our run), "
          "0.6040 (published);\nimage-only 0.6329. Those select on the fold they report; "
          "these do not.")


if __name__ == "__main__":
    main()


