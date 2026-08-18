#!/usr/bin/env python3
"""
Dissertation Figures 12 and 13 redrawn at full page size.

    python redraw_F6_embedding_maps.py

Author: Seajanth

WHY THIS EXISTS
---------------
The shipped F6_embedding_maps was 5.9 x 4.0 inches holding six scatter panels plus two
legends, and it entered the dissertation at 6.3 x 2.34 inches. At that size the fold
clusters in the uncorrected column are a few pixels across, the risk-tertile legend
overlaps the middle panel, and the legend column steals roughly a third of the width from
the panels it labels. Supervisor feedback was that the fold and site structure is one of
the more important things in the chapter and has to be readable at a glance.

WHAT CHANGED
------------
  * Split into two figures, one per question, as the feedback allowed. Four rows of
    scatter panels cannot fit on one page alongside a caption without shrinking the panels
    back to where they started.
      F12  fold-corrected embeddings, UMAP and PCA, coloured by predicted risk
      F13  the same embeddings uncorrected, coloured by validation fold and by source site
  * Each panel is about 2.5 x 2.4 inches instead of 1.5 x 0.9, so about 2.5 times the area,
    on figures 6.3 x 7.2 inches that still leave room for a caption underneath.
  * Legends live in their own column. They cannot overlap a panel because they are not
    drawn inside one.
  * The site colouring is new. Fold and site are confounded by construction here and the
    previous figure showed only fold, which understates the point: site is the variable
    that is not under our control.
  * Point size, titles and annotations roughly doubled.
  * Marker shape varies with colour in the fold and site rows, so the panels survive
    greyscale printing and are readable under the common colour vision deficiencies.

NOTHING ELSE CHANGED
--------------------
The projections, the fold correction, the seed and the separability numbers are the same
computation as make_umaps.py. This script reads the embeddings that make_umaps.py already
saved, so it cannot silently disagree with T8. It does not need the model, a GPU or the
patch features.
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.model_selection import LeaveOneOut, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
import umap

SEED, N_NEIGHBORS, MIN_DIST = 42, 15, 0.1

C = {"ink": "#161C24", "body": "#1F2A36", "muted": "#6A7684", "grid": "#D8E0E8"}
RISK_COLORS = ["#2C7FB8", "#9E9E9E", "#D2691E"]
FOLD_COLORS = ["#2C7FB8", "#D2691E", "#3E9B4F", "#8B5CF6", "#6A7684"]
SITE_COLORS = ["#2C7FB8", "#D2691E", "#3E9B4F", "#8B5CF6", "#B8336A", "#0F8B8D", "#9E9E9E"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X"]

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10,
    "axes.edgecolor": C["grid"], "axes.labelcolor": C["body"],
    "axes.titlecolor": C["ink"], "figure.facecolor": "white",
    "axes.facecolor": "white", "savefig.facecolor": "white",
    "pdf.fonttype": 42, "ps.fonttype": 42,
})


def decorrelate_fold(X, folds):
    """Centre and scale within each fold. Same as make_umaps.decorrelate_fold."""
    Xc = np.array(X, dtype=float, copy=True)
    for f in np.unique(folds):
        sel = folds == f
        mu, sd = Xc[sel].mean(axis=0), Xc[sel].std(axis=0)
        sd[sd < 1e-8] = 1.0
        Xc[sel] = (Xc[sel] - mu) / sd
    return Xc


def knn_separability(X, y, k=15):
    if len(set(y)) < 2:
        return float("nan")
    Xs = StandardScaler().fit_transform(X)
    k = min(k, len(y) - 1)
    return float(cross_val_score(KNeighborsClassifier(n_neighbors=k), Xs, y,
                                 cv=LeaveOneOut()).mean())


def collapse_sites(sites, keep_top=6):
    top = set(pd.Series(sites).value_counts().head(keep_top).index)
    return np.array([s if s in top else "other" for s in sites])


def scatter(ax, XY, y, levels, colors, note, use_markers):
    for k, v in enumerate(levels):
        m = np.asarray(y) == v
        ax.scatter(XY[m, 0], XY[m, 1], s=22, alpha=0.80, linewidths=0,
                   marker=MARKERS[k % len(MARKERS)] if use_markers else "o",
                   color=colors[k % len(colors)], label=str(v))
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color(C["grid"])
    if note:
        ax.text(0.025, 0.025, note, transform=ax.transAxes, fontsize=8.5,
                color=C["body"], zorder=6,
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.85))


def main():
    ap = argparse.ArgumentParser()
    here = Path(__file__).resolve().parent
    ap.add_argument("--npz", default=str(here / "figures" / "F6_embeddings.npz"))
    ap.add_argument("--t8", default=str(here / "tables" / "T8_embedding_separability.csv"))
    ap.add_argument("--out", default=str(here / "figures"))
    args = ap.parse_args()

    d = np.load(args.npz, allow_pickle=True)
    pid = np.asarray(d["patient_id"]).astype(str)
    folds = np.asarray(d["fold"]).astype(int)
    tert = np.asarray(d["tertile"]).astype(int)
    G_raw, I_raw = np.asarray(d["gene"], float), np.asarray(d["image"], float)
    G, I = decorrelate_fold(G_raw, folds), decorrelate_fold(I_raw, folds)

    site = collapse_sites([p.split("-")[1] for p in pid], 6)
    site_lv = [s for s in pd.Series(site).value_counts().index if s != "other"] + ["other"]
    t8 = pd.read_csv(args.t8).set_index("space")

    def proj(X):
        Xs = StandardScaler().fit_transform(X)
        return (umap.UMAP(n_neighbors=N_NEIGHBORS, min_dist=MIN_DIST,
                          random_state=SEED).fit_transform(Xs),
                PCA(n_components=2, random_state=SEED).fit_transform(Xs))

    print("projecting...")
    u_i, p_i = proj(I)
    u_g, p_g = proj(G)
    ur_i, _ = proj(I_raw)
    ur_g, _ = proj(G_raw)

    print("site separability...")
    site_knn = {"image": knn_separability(I_raw, site), "gene": knn_separability(G_raw, site)}
    site_chance = float(pd.Series(site).value_counts(normalize=True).max())

    risk_lv = ["low", "mid", "high"]
    risk_y = np.array(risk_lv)[tert]
    fold_lv = [f"fold {i}" for i in range(5)]
    fold_y = np.array(fold_lv)[folds]

    FIGS = [
        dict(
            stem="F12_embeddings_fold_corrected",
            title="Branch embeddings after within-fold correction",
            rows=[
                ("A   UMAP, coloured by predicted risk tertile",
                 u_i, u_g, risk_y, risk_lv, RISK_COLORS, False,
                 [f"kNN {100 * t8.loc['image', 'knn_risk_fold_corrected']:.0f}%  (chance 33%)",
                  f"kNN {100 * t8.loc['gene', 'knn_risk_fold_corrected']:.0f}%  (chance 33%)"],
                 "predicted\nrisk tertile"),
                ("B   PCA of the same embeddings, which cannot invent structure",
                 p_i, p_g, risk_y, risk_lv, RISK_COLORS, False,
                 ["", ""], "predicted\nrisk tertile"),
            ],
            caption=(
                "128-dimensional embeddings, each patient scored by the model of the fold it was "
                "held out from (n = 359), then centred and scaled within fold. That correction "
                "removes each checkpoint's arbitrary coordinate frame and leaves only within-fold "
                "variation, which is the only part that can carry patient information. "
                "Separability is leave-one-out 15-nearest-neighbour accuracy for the risk tertile "
                f"against the 33% chance rate. UMAP n_neighbors = {N_NEIGHBORS}, min_dist = "
                f"{MIN_DIST}, seed = {SEED}."
            ),
        ),
        dict(
            stem="F13_embeddings_uncorrected",
            title="The same embeddings without within-fold correction",
            rows=[
                ("A   UMAP, coloured by validation fold",
                 ur_i, ur_g, fold_y, fold_lv, FOLD_COLORS, True,
                 [f"fold recovered {100 * t8.loc['image', 'knn_fold_identity_uncorrected']:.1f}%  (chance 20%)",
                  f"fold recovered {100 * t8.loc['gene', 'knn_fold_identity_uncorrected']:.0f}%  (chance 20%)"],
                 "validation\nfold"),
                ("B   The same projections, coloured by tissue source site",
                 ur_i, ur_g, site, site_lv, SITE_COLORS, True,
                 [f"site recovered {100 * site_knn['image']:.0f}%  (chance {100 * site_chance:.0f}%)",
                  f"site recovered {100 * site_knn['gene']:.0f}%  (chance {100 * site_chance:.0f}%)"],
                 "tissue\nsource site"),
            ],
            caption=(
                "The embeddings of the previous figure with the within-fold correction omitted. "
                "The gene branch resolves into five clusters that are model identity rather than "
                "biology, and because the five folds are disjoint in tissue source site the same "
                "clusters separate sites. Separability is leave-one-out 15-nearest-neighbour "
                "accuracy against the majority-class rate. Sites are the six largest, with the "
                f"remaining 27 pooled as 'other'. UMAP n_neighbors = {N_NEIGHBORS}, min_dist = "
                f"{MIN_DIST}, seed = {SEED}."
            ),
        ),
    ]

    import textwrap
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    for spec in FIGS:
        fig = plt.figure(figsize=(6.3, 7.2))
        gs = fig.add_gridspec(2, 3, width_ratios=[1, 1, 0.32],
                              left=0.02, right=0.995, top=0.898, bottom=0.13,
                              wspace=0.07, hspace=0.24)
        ax = np.array([[fig.add_subplot(gs[r, c]) for c in range(3)] for r in range(2)])

        for r, (banner, XYi, XYg, y, lv, cols, mk, notes, legend_title) in enumerate(spec["rows"]):
            scatter(ax[r, 0], XYi, y, lv, cols, notes[0], mk)
            scatter(ax[r, 1], XYg, y, lv, cols, notes[1], mk)
            h, l = ax[r, 0].get_legend_handles_labels()
            ax[r, 2].axis("off")
            ax[r, 2].legend(h, l, loc="center left", frameon=False, fontsize=8.5,
                            title=legend_title, title_fontsize=8.5, handletextpad=0.3,
                            labelspacing=0.55, borderpad=0.2, markerscale=1.4)
            box = ax[r, 0].get_position()
            fig.text(0.02, box.y1 + 0.012, banner, fontsize=9.5, fontweight="bold",
                     color=C["body"], va="bottom")

        for c, name in enumerate(["Image branch", "Gene branch"]):
            box = ax[0, c].get_position()
            fig.text(box.x0 + box.width / 2, 0.930, name, fontsize=11, fontweight="bold",
                     color=C["ink"], ha="center", va="bottom")

        fig.suptitle(spec["title"], x=0.02, ha="left", fontsize=12.5,
                     fontweight="bold", y=0.982, color=C["ink"])
        fig.text(0.02, 0.012, "\n".join(textwrap.wrap(spec["caption"], 108)),
                 fontsize=6.9, color=C["muted"], linespacing=1.55, va="bottom")

        for ext in ("png", "pdf"):
            fig.savefig(out / f"{spec['stem']}.{ext}", dpi=300)
        plt.close(fig)
        print(f"wrote {out / (spec['stem'] + '.png')}")

    pd.DataFrame([
        {"space": s_, "label": "tissue source site (7 groups)",
         "knn_accuracy": round(site_knn[s_], 4), "chance": round(site_chance, 4),
         "n_patients": len(pid), "dims": 128, "correction": "none"}
        for s_ in ("image", "gene")
    ]).to_csv(out.parent / "tables" / "T8b_site_separability.csv", index=False)
    print("wrote T8b_site_separability.csv")


if __name__ == "__main__":
    main()
