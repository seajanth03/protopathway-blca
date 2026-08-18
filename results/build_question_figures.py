#!/usr/bin/env python3
"""
Figures for the question-structured manuscript. See ../Manuscript/MANUSCRIPT_PLAN.md.

    python build_question_figures.py

Styling, sizing and caption handling are imported from build_results.py so there is one
source of truth: vector PDF without a title for the thesis, 300 dpi PNG with a title for
slides, TrueType embedded, captions written to figures/captions_questions.md.

Built here:
    F7   Q1  each modality's signal beyond the other -- marginal and partial dCor
    F9   Q4  replication: gene-only at both learning rates against the published value
    F11  Q7  split structure: tissue source site by fold, with event rates

F8 (pathway and prototype grouping vs controls) and F10 (resource effect model-free vs
in-model) wait on the running arms.
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import build_results as B      # palette, rcParams, save(), CAPTIONS


def footnote(fig, ax, text, fontsize=6.5, gap=0.035):
    """Place a caption block below everything already drawn under the axes.

    Every footnote in this file used to sit at a hand-chosen negative figure coordinate.
    That offset is only correct for the axis-label height it was chosen against, so F8's
    caption landed on top of its own x-axis label. Measuring the lowest rendered edge of
    the axes, its tick labels and its axis label costs one extra draw and cannot go stale.
    save() uses bbox_inches='tight', so the canvas grows downward to include the block.
    """
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    boxes = [ax.get_window_extent(r)]
    boxes += [t.get_window_extent(r) for t in ax.get_xticklabels() if t.get_text()]
    if ax.xaxis.label.get_text():
        boxes.append(ax.xaxis.label.get_window_extent(r))
    low = min(b.y0 for b in boxes) / fig.bbox.height
    fig.text(0.01, low - gap, text, fontsize=fontsize, color=C["muted"],
             linespacing=1.5, va="top", wrap=True)
      # palette, rcParams, save(), CAPTIONS

HERE = Path(__file__).resolve().parent
T = HERE / "tables"
C = B.C


def _read(name):
    p = T / name
    return pd.read_csv(p) if p.exists() else None


# ---------------------------------------------------------------------------
def fig7_modality_signal():
    """Q1: does each modality carry survival signal beyond the other?"""
    t10 = _read("T10_partial_distance_correlation.csv")
    t12 = _read("T12_expression_signal.csv")
    if t10 is None or t12 is None:
        print("  F7 skipped (needs T10 and T12)"); return

    def g(df, key, col="pdcor"):
        r = df[df.test.str.contains(key, case=False, regex=False)]
        return (float(r.iloc[0][col]), float(r.iloc[0]["perm_p"])) if len(r) else (np.nan, np.nan)

    rows = [
        ("histology → survival\ngiven expression", *g(t10, "pdCor(image, time | gene ) [events only]"), C["wsi"]),
        ("expression → survival\ngiven histology", *g(t12, "pdCor(expression all genes, time | image)", "stat"), C["gene"]),
        ("gene EMBEDDING → survival\ngiven histology", *g(t10, "pdCor(gene,  time | image) [events only]"), C["muted"]),
    ]
    fig, ax = plt.subplots(figsize=(B.THESIS_WIDTH_IN - 1.2, 2.3))
    y = np.arange(len(rows))[::-1]
    for yi, (lab, stat, p, col) in zip(y, rows):
        ax.plot([0, stat], [yi, yi], color=col, lw=2.5, solid_capstyle="round", alpha=0.55)
        ax.plot(stat, yi, "o", ms=8, color=col, mec="white", mew=1.5, zorder=3)
        ax.annotate(f"p = {p:.3f}" if p >= 0.001 else "p < 0.001", (stat, yi),
                    textcoords="offset points", xytext=(9, 0), va="center",
                    fontsize=7.5, color=C["body"] if p < 0.05 else C["muted"])
    ax.axvline(0, color=C["ink"], lw=1.1, zorder=0)
    ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows], color=C["body"], fontsize=8)
    ax.set_xlabel("Partial distance correlation (uncensored patients)", color=C["body"])
    ax.grid(axis="x", color=C["grid"], lw=0.8); ax.set_axisbelow(True)
    ax.tick_params(left=False)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.set_title("Residual survival association in the data, and in what the branch retains",
                 loc="left", fontweight="bold", pad=12)
    # The old footnote read "Zero if and only if independent, so non-linear dependence is
    # included". That property belongs to distance correlation, NOT to the PARTIAL distance
    # correlation plotted here: a zero partial statistic is not equivalent to conditional
    # independence (Szekely and Rizzo 2014). The figure asserted a stronger guarantee than
    # its own statistic carries, and the caption is the only place a reader meets it.
    # The restriction to uncensored patients is also stated, because conditioning on the
    # event having occurred is a selection step, not a nuisance detail.
    fig.subplots_adjust(bottom=0.34)
    fig.text(0.01, 0.02,
             "Partial distance correlation is a residual-dependence measure; a zero value "
             "is not equivalent to\nconditional independence. Uncensored patients only "
             "(n = 156), so these are exploratory residual\nassociations, not incremental "
             "prognostic value in the full cohort. Permutation p, 4999 draws.",
             fontsize=6.5, color=C["muted"], linespacing=1.45)
    B.save(fig, "F7_modality_signal")


def fig9_replication():
    """Q4: the same arm at the released rate and at the paper's rate."""
    ours = [0.5379, 0.4420, 0.6061, 0.6329, 0.5177]      # gene-only, lr 1e-5, 40 epochs
    paper = [0.6178, 0.6009, 0.5076, 0.6677, 0.6093]     # gene-only, lr 1e-4, 100 epochs
    fig, ax = plt.subplots(figsize=(B.THESIS_WIDTH_IN - 1.2, 2.6))
    x = np.arange(5)
    ax.plot(x, ours, "-o", color=C["muted"], ms=6, lw=1.8, mec="white", mew=1.2,
            label=f"released config, lr 1e-5  (mean {np.mean(ours):.3f})")
    ax.plot(x, paper, "-o", color=C["gene"], ms=6, lw=1.8, mec="white", mew=1.2,
            label=f"paper config, lr 1e-4  (mean {np.mean(paper):.3f})")
    ax.axhline(0.604, color=C["ink"], lw=1.1, ls="--", zorder=0)
    ax.annotate("published 0.604", (0.02, 0.604), xycoords=("axes fraction", "data"),
                fontsize=7.5, color=C["ink"], va="bottom")
    ax.set_xticks(x); ax.set_xticklabels([f"fold {i}" for i in x])
    ax.set_ylabel("C-index", color=C["body"]); ax.set_xlim(-0.3, 5.0)
    ax.grid(axis="y", color=C["grid"], lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, fontsize=7.5, loc="lower left")
    ax.set_title("The genomic branch reaches the published value at the published rate",
                 loc="left", fontweight="bold", pad=12)
    footnote(fig, ax, "Genomics-only arm. Identical folds, seed and graph; only the "
                          "hyperparameters differ.", fontsize=7)
    B.save(fig, "F9_replication_learning_rate")


def fig11_split_structure():
    """Q7: every tissue source site falls inside a single fold."""
    t16 = _read("T16_split_structure.csv")
    if t16 is None:
        print("  F11 skipped (needs T16)"); return
    d = t16.sort_values(["fold", "n"], ascending=[True, False])
    fig, ax = plt.subplots(figsize=(B.THESIS_WIDTH_IN - 1.0, 2.8))
    fold_col = [C["full"], C["gene"], C["shuffled"], C["wsi"], C["muted"]]
    xs, seen, seen_labels = [], {}, []
    for i, r in enumerate(d.itertuples()):
        xs.append(i)
        ax.bar(i, r.n, color=fold_col[int(r.fold)], width=0.82, linewidth=0,
               label=f"fold {int(r.fold)}" if int(r.fold) not in seen else None)
        seen[int(r.fold)] = 1
        if r.n >= 10:
            # The labelled sites sit next to each other inside each fold block and differ
            # in height, so horizontal labels at any fixed offset collide -- "0.15" ran
            # into "0.27", "0.72" into "0.21". Set vertically, a label is one character
            # wide and cannot reach its neighbour whatever the bar heights are.
            ax.annotate(f"{r.event_rate:.2f}", (i, r.n), textcoords="offset points",
                        xytext=(0, 4), ha="center", va="bottom", rotation=90,
                        fontsize=6, color=C["muted"])
            seen_labels.append(i)
    ax.set_xticks(xs); ax.set_xticklabels(d.tss, rotation=90, fontsize=5.5)
    ax.set_ylabel("patients", color=C["body"])
    ax.grid(axis="y", color=C["grid"], lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_ylim(0, d.n.max() * 1.42)
    ax.legend(frameon=False, fontsize=7, ncol=5, loc="upper center", columnspacing=1.0)
    ax.set_title("Every tissue source site lies entirely within one fold",
                 loc="left", fontweight="bold", pad=12)
    footnote(fig, ax, "33 sites, none split across folds (chi2 = 1436, p = 7e-220). "
                          "Numbers above bars are event rates for sites with n >= 10.",
             fontsize=7)
    B.save(fig, "F11_split_structure")


def main():
    B.CAPTIONS.clear()
    fig7_modality_signal()
    fig9_replication()
    fig11_split_structure()

    lines = ["# Figure captions, question-structured manuscript", ""]
    for i, (name, c) in enumerate(sorted(B.CAPTIONS.items()), start=1):
        lines += [f"**{c['title']}**  ", f"`{name}.pdf`  "] + [f"{n}  " for n in c["notes"]] + [""]
    (B.FIGURES / "captions_questions.md").write_text("\n".join(lines), encoding="utf8")

    import pypdf
    for n in sorted(B.CAPTIONS):
        mb = pypdf.PdfReader(str(B.FIGURES / f"{n}.pdf")).pages[0].mediabox
        print(f"  {n:32} {float(mb.width) * 25.4 / 72:6.1f} x {float(mb.height) * 25.4 / 72:5.1f} mm")
    print(f"\nwrote {len(B.CAPTIONS)} figures + captions_questions.md")


if __name__ == "__main__":
    main()
