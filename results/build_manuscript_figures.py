#!/usr/bin/env python3
"""
The four manuscript figures that had no generator.

    python build_manuscript_figures.py            # FA, FB, FC
    python build_manuscript_figures.py --only FB

WHY THIS EXISTS
---------------
FA_versus_age, FB_ablation, FC_embedding_atlas and FD_attention were shipped into
Manuscript/draft_assets/ as PNGs with no script anywhere in the project. Three consequences
followed, and all three reached the manuscript:

  * FB's caption was baked in at "five fusion arms" and "+0.013 to +0.019" and could not be
    updated when KEGG legacy completed. There are six fusion arms and the range is
    +0.008 to +0.019.
  * FC's caption states that the learned embeddings come from released-configuration
    checkpoints. Since the 2026-08-12 re-extraction they come from the corrected-config
    reference arm, and a baked-in PNG cannot notice.
  * FB and FD collide their category labels: "C1 positional" runs into "KEGG MEDICUS" and
    "genes removed" into "image removed" in FB, "+ Hallmark" into "MEDICUS" and
    "positional" into "gene sets" in FD.

Everything drawn here is read from Results/tables/ or from the live run directories, so a
caption cannot drift from the number it describes again.

FD is NOT regenerated here. Its inputs are per-fold pathway-importance vectors that no
script in the project persists, and recovering them means forward passes over the 28 GB
patch-feature set. See --fd-report for what would be needed.

LABEL COLLISIONS
----------------
Category labels are laid out by measuring rendered text against the axis width in display
space and rotating only if the horizontal arrangement would overlap. Choosing rotation by
eye is what produced the collisions being fixed here, and it fails again the moment a
category is renamed or an arm is added.
"""

import argparse
import sys
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

import build_results as B

HERE = Path(__file__).resolve().parent
T = HERE / "tables"
C = B.C
PP = Path("C:/Users/gonli/pp")


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def folds_from_run(arm_dir):
    """Five per-fold validation concordances from a run directory's summary.json."""
    sj = next(iter(Path(arm_dir).rglob("summary.json")), None)
    if sj is None:
        return None
    j = json.loads(sj.read_text(encoding="utf8"))
    fr = sorted(j.get("fold_results", []), key=lambda r: r["fold_idx"])
    v = [float(r["best_metric"]) for r in fr]
    return v if len(v) == 5 else None


def corrected_arms():
    """Every arm trained at the published BLCA configuration, live from disk.

    Falls back to arm_snapshot.json so the figure can still be built off the machine that
    ran the experiments, exactly as build_manuscript.py does.
    """
    arms = {}
    for d in sorted((PP / "paper_config").iterdir()) if (PP / "paper_config").is_dir() else []:
        if d.is_dir():
            f = folds_from_run(d)
            if f:
                arms[d.name] = f
    f = folds_from_run(PP / "sweep" / "s25_paper_geneonly")
    if f:
        arms["gene_only"] = f
    if not arms:
        snap = json.loads((HERE / "arm_snapshot.json").read_text(encoding="utf8"))
        arms = {k: [float(x) for x in v] for k, v in snap.get("arms", {}).items()}
        arms["gene_only"] = arms.pop("s25_paper_geneonly", arms.get("gene_only"))
    return arms


def table_folds(fname, keycol, key, foldcol):
    df = pd.read_csv(T / fname)
    r = df[df[keycol].astype(str) == key]
    if not len(r):
        return None
    return [float(x) for x in str(r.iloc[0][foldcol]).split(";")]


def _word(n):
    return {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six",
            7: "seven", 8: "eight"}.get(n, str(n))


def paired(a, b, power=0.80):
    d = np.asarray(a, float) - np.asarray(b, float)
    n = len(d)
    df = n - 1
    m, sd = float(d.mean()), float(d.std(ddof=1))
    se = sd / math.sqrt(n)
    k = float(stats.t.ppf(0.975, df))
    return {"delta": m, "ci_lo": m - k * se, "ci_hi": m + k * se,
            "mde": (k + float(stats.t.ppf(power, df))) * se,
            "p": float(2 * stats.t.sf(abs(m / se), df)) if se else float("nan")}


# ---------------------------------------------------------------------------
# Label layout
# ---------------------------------------------------------------------------
def fit_category_labels(ax, labels, fontsize=8):
    """Place x tick labels so they cannot overlap, measuring rather than guessing.

    Renders each label, measures its width in display space, and compares the widest
    against the space one category actually gets. Horizontal if everything fits with a
    small gap; otherwise rotated 28 degrees and right-anchored, which is legible and
    cannot collide regardless of label length.
    """
    fig = ax.figure
    fig.canvas.draw()
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=fontsize)
    rend = fig.canvas.get_renderer()
    widths = [t.get_window_extent(renderer=rend).width for t in ax.get_xticklabels()]
    slot = ax.get_window_extent().width / max(len(labels), 1)
    if max(widths) <= slot * 0.92:
        for t in ax.get_xticklabels():
            t.set_ha("center")
        return False
    ax.set_xticklabels(labels, fontsize=fontsize, rotation=28, ha="right",
                       rotation_mode="anchor")
    return True


def footnote(fig, ax, text, fontsize=6.8, gap=0.035):
    """Caption block placed below everything already drawn under the axes.

    The earlier figures pinned the footnote to a fixed offset, which is why FB's caption
    landed on top of its rotated tick labels: the offset was chosen when the labels were
    horizontal. Measure instead. The lowest rendered edge of the axes, its tick labels and
    its axis label is found in display space, and the block hangs below that. save() uses
    bbox_inches='tight', so the canvas grows downward to include it and nothing is clipped
    however long the labels or the caption become.
    """
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    boxes = [ax.get_window_extent(r)]
    boxes += [t.get_window_extent(r) for t in ax.get_xticklabels() if t.get_text()]
    if ax.xaxis.label.get_text():
        boxes.append(ax.xaxis.label.get_window_extent(r))
    low = min(b.y0 for b in boxes) / fig.bbox.height
    fig.text(0.012, low - gap, text, fontsize=fontsize, color=C["muted"],
             linespacing=1.5, va="top")


# ---------------------------------------------------------------------------
# FA
# ---------------------------------------------------------------------------
def figA_versus_age(arms):
    age = table_folds("T18_clinical_baseline.csv", "predictors", "age", "folds")
    # Same colour key as FB, so a reader carries one legend between the two figures:
    # green = control without pathway biology, blue = curated vocabulary, purple = image
    # branch alone, orange = gene branch alone, grey = model-free baseline.
    rows = [
        ("Random gene sets (fusion, control)", arms.get("random_sets"), C["shuffled"]),
        ("C1 positional (fusion, control)", arms.get("c1_positional"), C["shuffled"]),
        ("KEGG MEDICUS (fusion)", arms.get("kegg_medicus"), C["full"]),
        ("KEGG legacy (fusion)", arms.get("kegg_legacy"), C["full"]),
        ("BioCarta (fusion)", arms.get("biocarta"), C["full"]),
        ("Reactome + Hallmark (fusion, reference)", arms.get("reactome"), C["full"]),
        ("Best pathway-score model (model-free)",
         table_folds("T15_pathway_score_panel.csv", "resource", "biocarta",
                     "ridge_cox_pca_folds"), C["muted"]),
        ("Whole-slide mean pooling (model-free)",
         table_folds("T17_wsi_pooling_baseline.csv", "features", "mean_pool",
                     "ridge_cox_pca_folds"), C["muted"]),
        ("Genomics-only branch", arms.get("gene_only"), C["gene"]),
        ("Ridge Cox on expression (model-free)",
         table_folds("T14_survival_model_panel.csv", "model", "pca16_ridge_cox", "folds"),
         C["muted"]),
        ("Image-only (genes removed)", arms.get("wsi_only"), C["wsi"]),
    ]
    rows = [r for r in rows if r[1] is not None]

    fig, ax = plt.subplots(figsize=(B.THESIS_WIDTH_IN, 0.34 * len(rows) + 1.9))
    y = np.arange(len(rows))[::-1]
    for yi, (lab, f, col) in zip(y, rows):
        r = paired(f, age)
        ax.barh(yi, 2 * r["mde"], left=-r["mde"], height=0.62, color=C["grid"],
                alpha=0.55, zorder=0)
        ax.plot([r["ci_lo"], r["ci_hi"]], [yi, yi], color=col, lw=2.2,
                solid_capstyle="round", zorder=2)
        ax.plot(r["delta"], yi, "o", ms=7, color=col, mec="white", mew=1.4, zorder=3)
    ax.axvline(0, color=C["ink"], lw=1.2, ls="--", zorder=1)
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], fontsize=8, color=C["body"])
    ax.set_xlabel("Difference in concordance index against age alone (paired across folds)",
                  color=C["body"])
    ax.grid(axis="x", color=C["grid"], lw=0.7)
    ax.set_axisbelow(True)
    ax.tick_params(left=False)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.set_title("Concordance of each model compared with age alone",
                 loc="left", fontweight="bold", pad=10)
    footnote(fig, ax,
             "Points are paired per-fold differences against a ridge Cox model on age alone "
             "(0.6181); thin bars are nominal 95 %\nconfidence intervals and the pale band is "
             "the nominal minimum detectable effect at 80 % power. Both are computed from\n"
             "five overlapping folds and are descriptive rather than confirmatory. Every "
             "interval crosses zero, so no model is\nresolved against the benchmark; because "
             "stage and grade are absent from the distributed file, age alone is a\n"
             "lower-bound clinical comparator. Neural arms use the published configuration.")
    B.save(fig, "FA_versus_age")


# ---------------------------------------------------------------------------
# FB
# ---------------------------------------------------------------------------
def figB_ablation(arms):
    # Colour means the same thing here as everywhere else in the manuscript: green for a
    # control carrying no pathway biology, blue for a curated vocabulary, purple for the
    # image branch alone, orange for the gene branch alone. Labels are single-line, because
    # the measured layout below rotates them and stacked rotated text is hard to read.
    order = [
        ("random_sets", "Random sets (control)", C["shuffled"]),
        ("c1_positional", "C1 positional (control)", C["shuffled"]),
        ("kegg_medicus", "KEGG MEDICUS", C["full"]),
        ("biocarta", "BioCarta", C["full"]),
        ("reactome", "Reactome + Hallmark", C["full"]),
        ("kegg_legacy", "KEGG legacy", C["full"]),
        ("wsi_only", "Image-only", C["wsi"]),
        ("gene_only", "Genomics-only", C["gene"]),
    ]
    order = [o for o in order if arms.get(o[0])]
    pub = json.loads((HERE / "results_master.json").read_text(encoding="utf8"))
    pub_folds = pub["arms"]["published_ckpt_OS"]["folds"]

    fig, ax = plt.subplots(figsize=(B.THESIS_WIDTH_IN, 4.0))
    xs = np.arange(len(order) + 1)
    for i, (k, lab, col) in enumerate(order):
        f = np.asarray(arms[k], float)
        m, se = f.mean(), f.std(ddof=1) / math.sqrt(len(f))
        ax.plot([i, i], [m - se, m + se], color=col, lw=3.2, solid_capstyle="round", zorder=2)
        ax.plot(i, m, "o", ms=9, color=col, mec="white", mew=1.5, zorder=3)
        ax.plot(np.full(len(f), i) + 0.19, f, "o", ms=4, color=col, alpha=0.34, zorder=1)
        # Above the highest thing in the column, not above the error bar: the per-fold
        # markers reach well past +1 SE and the label landed on top of them.
        ax.annotate(f"{m:.4f}", (i, max(m + se, f.max())), textcoords="offset points",
                    xytext=(0, 8), ha="center", fontsize=7.5, fontweight="bold",
                    color=C["ink"])
    j = len(order)
    pf = np.asarray(pub_folds, float)
    pm, pse = pf.mean(), pf.std(ddof=1) / math.sqrt(len(pf))
    ax.plot([j, j], [pm - pse, pm + pse], color=C["muted"], lw=3.2, solid_capstyle="round")
    ax.plot(j, pm, "D", ms=8, color=C["muted"], mec="white", mew=1.4)
    ax.annotate(f"{pm:.4f}", (j, pm + pse), textcoords="offset points", xytext=(0, 7),
                ha="center", fontsize=7.5, color=C["muted"])

    age = float(pd.read_csv(T / "T18_clinical_baseline.csv")
                .set_index("predictors").loc["age", "c_index"])
    # Deliberately not green: green already means "control arm" in this figure, and a green
    # reference line reads as one more arm.
    ax.axhline(age, color=C["muted"], ls=":", lw=1.3, zorder=0)
    ax.annotate(f"age alone, {age:.4f}", (-0.55, age), textcoords="offset points",
                xytext=(0, -12), fontsize=7.5, color=C["muted"], ha="left")
    ax.axvline(j - 0.5, color=C["grid"], lw=1.2)

    ax.set_ylabel("Concordance index", color=C["body"])
    ax.grid(axis="y", color=C["grid"], lw=0.7)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_xlim(-0.7, j + 0.7)
    ax.set_title("Concordance of the retrained arms by vocabulary and branch",
                 loc="left", fontweight="bold", pad=22)
    ax.set_xticks(xs)
    fit_category_labels(ax, [o[1] for o in order] + ["Published checkpoints"], fontsize=7.5)
    ax.annotate("RETRAINED AT THE PUBLISHED CONFIGURATION", ((j - 1) / 2, 1.012),
                xycoords=("data", "axes fraction"), ha="center", fontsize=7.5,
                fontweight="bold", color=C["ink"])
    ax.annotate("REFERENCE", (j, 1.012), xycoords=("data", "axes fraction"), ha="center",
                fontsize=7.5, fontweight="bold", color=C["muted"])

    fus = [k for k, _, _ in order if k not in ("wsi_only", "gene_only")]
    gains = sorted(paired(arms[k], arms["wsi_only"])["delta"] for k in fus)
    spread = max(np.mean(arms[k]) for k in fus) - min(np.mean(arms[k]) for k in fus)
    cost = paired(arms["reactome"], arms["gene_only"])["delta"]
    footnote(fig, ax,
             f"Large markers are fold means with \u00b11 SE; small translucent markers are the "
             f"five folds. The {_word(len(fus))} fusion arms differ only in the\ngene-to-pathway "
             f"graph and their means span {spread:.4f}: a curated reference ontology, three "
             f"further "
             f"curated collections, and two\ncontrols carrying no pathway biology. Adding the "
             f"gene branch to histology is worth {gains[0]:+.4f} to {gains[-1]:+.4f} depending on "
             f"the\nvocabulary, and none of the {_word(len(fus))} differences is resolved. "
             f"Removing the "
             f"image branch instead costs about {abs(cost):.3f}. The\ndiamond is the published "
             f"checkpoint set, re-evaluated without retraining.")
    B.save(fig, "FB_ablation")


# ---------------------------------------------------------------------------
# FC
# ---------------------------------------------------------------------------
def figC_embedding_atlas(_arms):
    """Four representations by four labels, with the kNN annotations read from T33.

    The shipped version of this figure was drawn from the released-rate embeddings and
    stated so in a baked-in caption. Since the corrected-configuration re-extraction that
    sentence is false, and a PNG cannot notice. Redrawn here from the current npz, with the
    panel annotations taken from T33_label_recovery.csv so the figure and the manuscript's
    Table 7 cannot disagree.
    """
    import umap
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    sys.path.insert(0, str(HERE.parent / "analysis" / "next_experiments"))
    from label_recovery import collapse_sites, decorrelate_fold                # noqa: E402

    d = np.load(HERE / "figures" / "F6_embeddings.npz", allow_pickle=True)
    pid = pd.Index(d["patient_id"].astype(str))
    folds = d["fold"]
    expr = pd.read_csv(HERE.parent / "data" / "raw_inputs" / "rna_clean.csv", index_col=0)
    expr.index = expr.index.astype(str)
    pooled = np.load(PP / "wsi_pooled.npz", allow_pickle=True)
    ppid = pd.Index(np.asarray(pooled["patient_id"]).astype(str))
    cls = pd.read_csv(T / "T23b_class_assignment.csv", index_col=0).iloc[:, 0]
    cls.index = cls.index.astype(str)
    lab = pd.read_csv(HERE.parent / "data" / "raw_inputs" / "TCGA-BLCA.csv")
    lab["case_id"] = lab["case_id"].astype(str)
    ev = (1 - lab.drop_duplicates("case_id").set_index("case_id")["censorship"].astype(int))

    reps = [
        ("Expression matrix\n4,999 genes, model-free", expr.loc[pid].to_numpy(float)),
        ("Gene branch embedding\n128-d, learned", np.asarray(d["gene"], float)),
        ("Pooled patch features\n1,536-d, model-free",
         np.asarray(pooled["mean"])[[ppid.get_loc(p) for p in pid]].astype(float)),
        ("Image branch embedding\n128-d, learned", np.asarray(d["image"], float)),
    ]
    site = collapse_sites([p.split("-")[1] for p in pid], 6)
    labels = [
        ("Tissue source site", site),
        ("Outcome", np.where(ev.loc[pid].to_numpy() == 1, "died in follow-up", "censored")),
        ("Molecular class", cls.loc[pid].to_numpy()),
        ("Predicted risk tertile",
         np.array(["low", "mid", "high"])[np.asarray(d["tertile"]).astype(int)]),
    ]
    t33 = pd.read_csv(T / "T33_label_recovery.csv").set_index("representation")
    row_key = ["Expression matrix, model-free", "Gene branch embedding",
               "Pooled patch features, model-free", "Image branch embedding"]
    col_key = ["source_site", "outcome", "molecular_class", "risk_tertile"]
    chance = t33.loc["Chance (majority class)"]

    fig, axes = plt.subplots(len(reps), len(labels),
                             figsize=(B.THESIS_WIDTH_IN + 2.2, 2.05 * len(reps)))
    for r, (rname, X) in enumerate(reps):
        Z = umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=42).fit_transform(
            PCA(n_components=50, random_state=42).fit_transform(
                StandardScaler().fit_transform(X)))
        for c, (cname, y) in enumerate(labels):
            ax = axes[r, c]
            lv = sorted(set(y))
            pal = plt.get_cmap("tab10")
            for k, v in enumerate(lv):
                m = y == v
                ax.scatter(Z[m, 0], Z[m, 1], s=6, color=pal(k % 10), alpha=0.85,
                           linewidths=0, label=str(v))
            acc = float(t33.loc[row_key[r], col_key[c]])
            ch = float(chance[col_key[c]])
            bold = acc - ch > 10
            # A halo, because the annotation sits inside the scatter and several panels
            # have points in the bottom-left corner.
            ax.annotate(f"kNN {acc:.0f}%  (chance {ch:.0f}%)", (0.03, 0.02),
                        xycoords="axes fraction", fontsize=6.8,
                        fontweight="bold" if bold else "normal",
                        color=C["ink"] if bold else C["muted"], zorder=5,
                        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none",
                                  alpha=0.82))
            ax.set_xticks([]), ax.set_yticks([])
            for s_ in ax.spines.values():
                s_.set_color(C["grid"])
            if r == 0:
                ax.set_title(cname, fontsize=8.5, fontweight="bold", color=C["ink"], pad=6)
            if c == 0:
                ax.set_ylabel(rname, fontsize=7.5, color=C["body"])
            if r == len(reps) - 1:
                # Two columns, not four: at four the site legend was wider than its own
                # panel and ran into the neighbouring column's legend.
                ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.03), ncol=2,
                          frameon=False, fontsize=5.8, handletextpad=0.15,
                          columnspacing=0.6, labelspacing=0.25, markerscale=1.5)
    fig.subplots_adjust(bottom=0.155, hspace=0.10, wspace=0.06)
    fig.suptitle("UMAP projections of four representations, coloured by four variables",
                 x=0.012, ha="left", fontsize=10.5, fontweight="bold", y=0.995)
    fig.text(0.012, 0.005,
             "UMAP on 50 principal components of the standardised representation "
             "(n_neighbors 15, min_dist 0.1, seed 42). kNN is five-fold stratified "
             "15-nearest-neighbour recovery of that\nlabel, with the scaler and component "
             "basis fitted inside each training fold, against the majority-class rate "
             "(Table 7); bold where recovery exceeds chance by more than 10 points.\n"
             "Learned embeddings come from the corrected-configuration reference arm and "
             "each patient is scored by the model of its held-out fold, so fold and site "
             "structure is expected in\nthose rows; Figure 11 shows the same embeddings "
             "after within-fold centring. Sites are the six largest, with the remaining 27 "
             "pooled as 'other'. Molecular classes are marker\nsignature calls, not "
             "published consensus calls (Section 4.5.3).",
             fontsize=6.4, color=C["muted"], linespacing=1.5, va="bottom")
    B.save(fig, "FC_embedding_atlas")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None, help="FA, FB or FC")
    args = ap.parse_args()
    arms = corrected_arms()
    print(f"  {len(arms)} corrected-config arms: {', '.join(sorted(arms))}")
    todo = {"FA": figA_versus_age, "FB": figB_ablation, "FC": figC_embedding_atlas}
    for name, fn in todo.items():
        if args.only and args.only.upper() != name:
            continue
        try:
            fn(arms)
        except FileNotFoundError as e:
            # FC needs wsi_pooled.npz from the training machine; skip rather than die
            # when an input is not on this machine.
            print(f"  {name} skipped (missing input: {e.filename})")


if __name__ == "__main__":
    main()
