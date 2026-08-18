#!/usr/bin/env python3
"""
Embedding maps for the TCGA-BLCA cohort: where patients sit in the image branch's
space versus the gene branch's space, and where pathways sit in importance space.

    python make_umaps.py --run <experiment_dir> --out ../../../Results/figures

WHY THIS FIGURE
---------------
The study's central claim is that the gene branch is representation-limited: it cannot
fit its training data under any of the configurations swept, while the image branch
reaches 0.65-0.72. That claim is currently supported only by numbers. If it is true,
patients should be visibly spread in the image branch's embedding space and collapsed
in the gene branch's, and the difference should be measurable, not just visible.

METHODOLOGICAL CARE
-------------------
UMAP is easy to over-read. Its layout depends on n_neighbors and min_dist, it does not
preserve global distances, and it will happily produce apparent clusters from noise.
So this script does three things a bare UMAP does not:

  1. Every UMAP panel is paired with a PCA panel of the same data. PCA is deterministic
     and cannot invent structure, so if a separation appears in UMAP but not in PCA it
     should not be claimed.
  2. Every panel carries a QUANTITATIVE separability score: leave-one-out kNN accuracy
     for predicting risk tertile from the embedding, against the 33.3% chance level.
     The figure then makes a measurable claim rather than a visual one.
  3. Hyperparameters and the random seed are printed on the figure, so it is reproducible
     and a reader can see they were not tuned to produce the picture.

Embeddings come from the model itself: forward(..., return_embeddings=True) returns
(logits, pathway_mean, wsi_embedding), both 128-d per patient. Patients are embedded
using the checkpoint of the fold in which they were held out, so no patient is
represented by a model that trained on it.
"""

import argparse
import json
import pickle
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from sklearn.model_selection import LeaveOneOut, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
import umap

SEED = 42
N_NEIGHBORS = 15
MIN_DIST = 0.1

C = {"full": "#2C7FB8", "gene": "#D2691E", "shuffled": "#3E9B4F", "wsi": "#8B5CF6",
     "ink": "#161C24", "body": "#1F2A36", "muted": "#6A7684", "grid": "#D8E0E8"}
RISK_COLORS = ["#2C7FB8", "#9E9E9E", "#D2691E"]   # low / mid / high risk tertile

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9,
    "axes.labelsize": 8, "axes.titlesize": 9,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.edgecolor": C["grid"], "axes.labelcolor": C["body"],
    "xtick.color": C["muted"], "ytick.color": C["muted"],
    "axes.titlecolor": C["ink"], "figure.facecolor": "white",
    "axes.facecolor": "white", "savefig.facecolor": "white",
    "pdf.fonttype": 42, "ps.fonttype": 42,
})


def knn_separability(X, y, k=15):
    """Leave-one-out kNN accuracy for predicting the label from the embedding.
    Reported against the 1/n_classes chance level. This is the number that decides
    whether an apparent separation in the layout is real."""
    if len(set(y)) < 2:
        return float("nan")
    Xs = StandardScaler().fit_transform(X)
    k = min(k, len(y) - 1)
    scores = cross_val_score(KNeighborsClassifier(n_neighbors=k), Xs, y, cv=LeaveOneOut())
    return float(scores.mean())


def decorrelate_fold(X, folds):
    """Centre and scale within each fold.

    Each patient is embedded by the checkpoint of the fold it was held out from, so
    every fold has its own arbitrary coordinate frame. When a branch barely
    distinguishes patients its output collapses toward a per-model constant, and the
    five folds then appear as five tidy clusters that look like biology and are not.
    That artefact also inflates the kNN score: leave-one-out neighbours are almost
    all same-fold, so any imbalance of risk tertiles across folds scores above chance
    with no patient-level signal at all.

    Removing the per-fold mean and scale leaves only within-fold variation, which is
    the only part that can carry patient information. The uncorrected view is kept as
    a diagnostic panel rather than discarded.
    """
    Xc = np.array(X, dtype=float, copy=True)
    for f in np.unique(folds):
        sel = folds == f
        mu = Xc[sel].mean(axis=0)
        sd = Xc[sel].std(axis=0)
        sd[sd < 1e-8] = 1.0
        Xc[sel] = (Xc[sel] - mu) / sd
    return Xc


def embed_patients(run_dir, device="cpu"):
    """Per-patient gene and image embeddings, each from its own held-out fold."""
    sys.path.insert(0, str(REPO))
    from omegaconf import OmegaConf
    from utils.dataset import load_dataset_components, create_fold_datasets
    from models.factory import build_model

    cfg = OmegaConf.load(run_dir / "config.yaml")
    comp = load_dataset_components(cfg)
    splits = comp["splits"]

    rows = []
    for fold_name, fold_splits in splits["CV"].items():
        fi = int(fold_name.split()[-1])
        ckpt = run_dir / f"best_fold_{fi}.pt"
        if not ckpt.exists():
            print(f"  fold {fi}: no checkpoint, skipped")
            continue

        # Mirror experiments/train.py exactly: same kwargs, same cached centroids.
        # Rebuilding the model differently from how it was trained would silently
        # produce embeddings from a different architecture than the checkpoint.
        _, val_ds = create_fold_datasets(comp, fold_splits, cfg)
        kw = {"num_genes": comp["graph_data"]["num_genes"],
              "num_pathways": comp["graph_data"]["num_pathways"],
              "wsi_centroids": None}
        K = cfg.model.wsi_encoder.num_prototypes
        cpath = Path(cfg.paths.processed_dir) / "centroids" / f"K{K}" / f"centroids_fold_{fi}.pt"
        if cpath.exists():
            kw["wsi_centroids"] = torch.load(cpath, weights_only=True)

        model = build_model(cfg, **kw).to(device)
        state = torch.load(ckpt, map_location=device, weights_only=False)
        model.load_state_dict(state.get("model_state_dict", state)
                              if isinstance(state, dict) else state)
        model.eval()

        with torch.no_grad():
            for i in range(len(val_ds)):
                d = val_ds[i].to(device)
                out = model(d, return_embeddings=True)
                if not (isinstance(out, tuple) and len(out) == 3):
                    raise SystemExit("model did not return embeddings; check protopath.py")
                _, pathway_mean, wsi_emb = out
                rows.append({
                    "patient_id": str(getattr(d, "patient_id", f"{fi}_{i}")), "fold": fi,
                    "gene": np.asarray(pathway_mean.detach().cpu()).ravel(),
                    "image": np.asarray(wsi_emb.detach().cpu()).ravel(),
                })
        print(f"  fold {fi}: {len(val_ds)} patients embedded")
        del model
    return pd.DataFrame(rows)


def load_risk(run_dir):
    """Per-patient risk score and event from the saved predictions."""
    frames = []
    for f in sorted((run_dir / "evaluation").glob("predictions_fold_*.csv")):
        frames.append(pd.read_csv(f))
    if not frames:
        return None
    df = pd.concat(frames, ignore_index=True)
    df["patient_id"] = df["patient_id"].astype(str)
    return df


FOLD_COLORS = ["#2C7FB8", "#D2691E", "#3E9B4F", "#8B5CF6", "#6A7684"]


def panel(ax, XY, labels, title, score=None, chance=None, legend=False, by_fold=False):
    names = [f"fold {i}" for i in range(5)] if by_fold else ["low", "mid", "high"]
    cols = FOLD_COLORS if by_fold else RISK_COLORS
    for t in sorted(set(labels)):
        sel = labels == t
        ax.scatter(XY[sel, 0], XY[sel, 1], s=9, alpha=0.75, linewidths=0,
                   color=cols[int(t)], label=names[int(t)])
    ax.set_title(title, loc="left", fontweight="bold", fontsize=8)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ("top", "right", "bottom", "left"):
        ax.spines[s].set_visible(False)
    if score is not None:
        txt = "kNN n/a" if np.isnan(score) else f"kNN {score * 100:.0f}% (chance {chance * 100:.0f}%)"
        ax.text(0.02, 0.02, txt, transform=ax.transAxes, fontsize=7,
                color=C["body"] if not np.isnan(score) and score > chance + 0.05 else C["muted"])
    if legend:
        ax.legend(frameon=False, fontsize=6.5, loc="upper right",
                  title="risk tertile" if not by_fold else "fold",
                  title_fontsize=6.5, handletextpad=0.2, borderpad=0.2, labelspacing=0.25)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="experiment dir containing best_fold_*.pt")
    ap.add_argument("--out", default="../../../Results/figures")
    ap.add_argument("--device", default="cpu",
                    help="cpu by default so this never contends with a training run")
    args = ap.parse_args()

    run_dir = Path(args.run).resolve()
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    print("extracting embeddings...")
    emb = embed_patients(run_dir, args.device)
    risk = load_risk(run_dir)
    if risk is not None:
        emb = emb.merge(risk[["patient_id", "risk_score", "event"]],
                        on="patient_id", how="left")
    if "risk_score" not in emb or emb["risk_score"].isna().all():
        raise SystemExit("no risk scores found; run `main.py evaluate` on this run first")

    emb = emb.dropna(subset=["risk_score"]).reset_index(drop=True)
    tert = pd.qcut(emb["risk_score"], 3, labels=[0, 1, 2]).astype(int).values
    folds = emb["fold"].values
    G_raw = np.vstack(emb["gene"].values)
    I_raw = np.vstack(emb["image"].values)
    G, I = decorrelate_fold(G_raw, folds), decorrelate_fold(I_raw, folds)
    print(f"  {len(emb)} patients | gene {G.shape} | image {I.shape}")

    np.savez_compressed(out_dir / "F6_embeddings.npz", patient_id=emb["patient_id"].values,
                        fold=folds, risk=emb["risk_score"].values, tertile=tert,
                        gene=G_raw, image=I_raw)

    def proj(X):
        Xs = StandardScaler().fit_transform(X)
        return (umap.UMAP(n_neighbors=N_NEIGHBORS, min_dist=MIN_DIST,
                          random_state=SEED).fit_transform(Xs),
                PCA(n_components=2, random_state=SEED).fit_transform(Xs))

    fig, axes = plt.subplots(2, 3, figsize=(5.9, 4.0))
    for col, (X, Xr, name) in enumerate([(I, I_raw, "image"), (G, G_raw, "gene")]):
        u, p = proj(X)
        s = knn_separability(X, tert)
        panel(axes[0, col], u, tert, f"{name} branch, UMAP", s, 1 / 3, legend=(col == 1))
        panel(axes[1, col], p, tert, f"{name} branch, PCA", s, 1 / 3)
    # Diagnostic column: the SAME embeddings without fold correction, coloured by fold.
    ug, _ = proj(G_raw)
    ui, _ = proj(I_raw)
    panel(axes[0, 2], ug, folds, "gene, uncorrected", by_fold=True, legend=True)
    panel(axes[1, 2], ui, folds, "image, uncorrected", by_fold=True)

    fig.text(0.01, 0.005,
             f"128-d embeddings, each patient from its held-out fold, centred and scaled "
             f"within fold. Right column: same data uncorrected, coloured by fold; the gene "
             f"branch's five clusters are model identity, not biology. "
             f"UMAP n_neighbors={N_NEIGHBORS}, min_dist={MIN_DIST}, seed={SEED}.",
             fontsize=6, color=C["muted"])
    fig.tight_layout(rect=(0, 0.045, 1, 1))
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"F6_embedding_maps.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out_dir / 'F6_embedding_maps.pdf'}")

    rows = []
    for name, Xr, Xc in [("image", I_raw, I), ("gene", G_raw, G)]:
        rows.append({"space": name,
                     "knn_risk_uncorrected": round(knn_separability(Xr, tert), 4),
                     "knn_risk_fold_corrected": round(knn_separability(Xc, tert), 4),
                     "knn_fold_identity_uncorrected": round(knn_separability(Xr, folds), 4),
                     "chance_risk": round(1 / 3, 4), "chance_fold": round(1 / 5, 4),
                     "n_patients": len(emb), "dims": Xr.shape[1]})
    pd.DataFrame(rows).to_csv(out_dir.parent / "tables" / "T8_embedding_separability.csv",
                              index=False)
    print("wrote T8_embedding_separability.csv")
    print(pd.DataFrame(rows).to_string(index=False))


REPO = Path(__file__).resolve().parents[2] / "ProtoPathway"

if __name__ == "__main__":
    main()
