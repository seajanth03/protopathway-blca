#!/usr/bin/env python3
"""
What survives encoding: recovery of four labels from each of six representations.

    python label_recovery.py --emb ../../../Results/figures/F6_embeddings.npz \
        --expr ../assets/raw_inputs/TCGA-BLCA/rna_clean.csv \
        --pooled C:/Users/gonli/pp/wsi_pooled.npz --out ../../../Results

WHY THIS EXISTS
---------------
The manuscript's representation argument rests on a six-by-four table: molecular class is
recoverable from the expression matrix but much less so from the gene branch's embedding,
while tissue source site runs the other way. That table was reported without a script,
which meant three things. It could not be re-derived when the embeddings were
re-extracted, so its learned-representation rows silently described released-rate
checkpoints after the corrected-rate extraction replaced them. Its "chance" row was
undefined: the source-site column reports a 46 % majority rate that no 33-level site
variable can produce, since the largest site holds 47 of 359 patients (13.1 %). And the
strictness of the nearest-neighbour protocol was unstated.

All three are settled here.

SOURCE SITE IS COLLAPSED, AND THAT IS WHY CHANCE IS 46 %
--------------------------------------------------------
33 sites over 359 patients leaves 14 sites with fewer than five patients, which no
stratified five-fold split can handle. Sites are therefore kept individually down to a
minimum size and pooled into a single "other" level below it. With the six largest sites
kept (FD, XF, DK, ZF, CF, E7) the pooled level holds 164 patients, 45.7 % -- the 46 %
the table reports. The threshold is a parameter here rather than an unstated choice.

PROTOCOL
--------
Scaler and PCA are fitted inside each training fold, not on the whole cohort. Fitting them
once outside the loop lets the held-out patients influence the basis they are then scored
in, which inflates every row. This is stricter than the original table and the numbers
move slightly as a result.

Risk tertile is included because the manuscript cites it, but it is close to circular for
the learned rows: the tertile is derived from the risk score, which is computed from the
embedding being asked to predict it. It is a description of the embedding, not evidence.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
K_NEIGHBOURS = 15
N_PCA = 50
N_SPLITS = 5


def collapse_sites(sites, keep_top=6):
    """Keep the keep_top largest tissue source sites; pool the rest as 'other'."""
    top = pd.Series(sites).value_counts().head(keep_top).index
    return np.array([s if s in set(top) else "other" for s in sites])


def recover(X, y, seed=SEED):
    """Stratified k-fold 15-NN accuracy on PCs, with the basis fitted per training fold."""
    n_comp = min(N_PCA, X.shape[1], X.shape[0] - X.shape[0] // N_SPLITS - 1)
    pipe = make_pipeline(StandardScaler(),
                         PCA(n_components=n_comp, random_state=seed),
                         KNeighborsClassifier(n_neighbors=K_NEIGHBOURS))
    cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
    return float(cross_val_score(pipe, X, y, cv=cv, scoring="accuracy").mean())


def decorrelate_fold(X, folds):
    Xc = np.array(X, dtype=float, copy=True)
    for f in np.unique(folds):
        s = folds == f
        mu, sd = Xc[s].mean(axis=0), Xc[s].std(axis=0)
        sd[sd < 1e-8] = 1.0
        Xc[s] = (Xc[s] - mu) / sd
    return Xc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb", required=True)
    ap.add_argument("--expr", required=True)
    ap.add_argument("--pooled", required=True, help="wsi_pooled.npz, mean-pooled UNI2-h")
    ap.add_argument("--classes", default=None,
                    help="T23b_class_assignment.csv (default: alongside --out)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--keep-top-sites", type=int, default=6)
    args = ap.parse_args()

    out = Path(args.out).resolve()
    d = np.load(args.emb, allow_pickle=True)
    pid = pd.Index(d["patient_id"].astype(str))
    folds = d["fold"]
    G_raw, I_raw = np.asarray(d["gene"], float), np.asarray(d["image"], float)
    risk_tertile = np.asarray(d["tertile"])

    expr = pd.read_csv(args.expr, index_col=0)
    expr.index = expr.index.astype(str)
    pooled = np.load(args.pooled, allow_pickle=True)
    pooled_pid = pd.Index(np.asarray(pooled["patient_id"]).astype(str))

    cls_path = Path(args.classes) if args.classes else out / "tables" / "T23b_class_assignment.csv"
    cls = pd.read_csv(cls_path, index_col=0).iloc[:, 0]
    cls.index = cls.index.astype(str)

    # Outcome. The distributed clinical file uses the SurvPath convention, where
    # `censorship` is 1 for a CENSORED patient, so the event indicator is its complement.
    # Accuracy is invariant to flipping a binary label, but the column is named for what
    # it is so that a later reader does not read the rows backwards. The file carries one
    # row per slide, so it is deduplicated to one row per case first.
    labels_csv = Path(args.expr).parent / "TCGA-BLCA.csv"
    outcome = None
    if labels_csv.exists():
        lab = pd.read_csv(labels_csv)
        lab["case_id"] = lab["case_id"].astype(str)
        lab = lab.drop_duplicates(subset="case_id").set_index("case_id")
        if "censorship" in lab.columns:
            outcome = (1 - lab["censorship"].astype(int)).rename("event")

    keep = pid.isin(expr.index) & pid.isin(pooled_pid) & pid.isin(cls.index)
    if outcome is not None:
        keep &= pid.isin(outcome.index)
    keep = np.asarray(keep)
    print(f"{keep.sum()} of {len(pid)} patients have every representation and every label")

    pid_k = pid[keep]
    folds_k = folds[keep]
    G_raw, I_raw = G_raw[keep], I_raw[keep]
    G_cor, I_cor = decorrelate_fold(G_raw, folds_k), decorrelate_fold(I_raw, folds_k)
    Xe = expr.loc[pid_k].to_numpy(float)
    Xp = np.asarray(pooled["mean"])[[pooled_pid.get_loc(p) for p in pid_k]].astype(float)

    sites = collapse_sites([p.split("-")[1] for p in pid_k], args.keep_top_sites)
    y = {
        "source_site": sites,
        "molecular_class": cls.loc[pid_k].to_numpy(),
        "risk_tertile": risk_tertile[keep].astype(str),
    }
    if outcome is not None:
        y["outcome"] = outcome.loc[pid_k].to_numpy().astype(int).astype(str)

    site_counts = pd.Series(sites).value_counts()
    print(f"source site collapsed to {len(site_counts)} levels "
          f"(top {args.keep_top_sites} kept); largest is "
          f"'{site_counts.index[0]}' at {site_counts.iloc[0]}/{len(sites)} "
          f"= {100 * site_counts.iloc[0] / len(sites):.1f}%\n")

    reps = [
        ("Expression matrix, model-free", Xe),
        ("Gene branch embedding", G_raw),
        ("Gene branch, fold-corrected", G_cor),
        ("Pooled patch features, model-free", Xp),
        ("Image branch embedding", I_raw),
        ("Image branch, fold-corrected", I_cor),
    ]
    label_order = [k for k in ("source_site", "outcome", "molecular_class", "risk_tertile")
                   if k in y]

    rows = []
    hdr = f"{'representation':36}" + "".join(f"{l:>18}" for l in label_order)
    print(hdr)
    print("-" * len(hdr))
    for name, X in reps:
        rec = {"representation": name}
        line = f"{name:36}"
        for l in label_order:
            a = recover(X, y[l])
            rec[l] = round(100 * a, 1)
            line += f"{100 * a:17.1f}%"
        rows.append(rec)
        print(line)

    chance = {"representation": "Chance (majority class)"}
    line = f"{'Chance (majority class)':36}"
    for l in label_order:
        c = pd.Series(y[l]).value_counts().iloc[0] / len(y[l])
        chance[l] = round(100 * c, 1)
        line += f"{100 * c:17.1f}%"
    rows.append(chance)
    print(line)

    df = pd.DataFrame(rows)
    p = out / "tables" / "T33_label_recovery.csv"
    p.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(p, index=False)
    print(f"\nwrote {p}")
    print("\nReading guide: these are accuracies of a nearest-neighbour probe, not fractions "
          "of\ninformation. A drop from 66% to 40% means weaker neighbourhood structure for "
          "that\nlabel, not that 26% of subtype identity was destroyed. The risk-tertile "
          "column is\nnear-circular for the two learned rows and is descriptive only.")


if __name__ == "__main__":
    main()
