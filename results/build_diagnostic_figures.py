#!/usr/bin/env python3
"""
Diagnostic and headline figures.

    python build_diagnostic_figures.py

Styling and sizing come from build_results.py so every figure in the thesis matches.

    F8   Q2  pathway and prototype grouping against their controls  (headline)
    F15  Q0  risk-stratified Kaplan-Meier, the standard survival figure this study lacks
    F16  Q4  training curves at both learning rates: under-training, overfitting, and why
             the training C-index is not a measure of fit

F15 and F16 were originally numbered F12 and F13. They were renamed so the numbers
F12 and F13 belong only to the dissertation's Figures 12 and 13, the embedding maps
written by redraw_F6_embedding_maps.py. F15 needs per-patient predictions and F16
needs training logs; neither is shipped in this repository, so both skip cleanly
when their inputs are absent.
"""

import json
import re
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


HERE = Path(__file__).resolve().parent
T = HERE / "tables"
C = B.C
PP = Path("C:/Users/gonli/pp")


def _read(n):
    p = T / n
    return pd.read_csv(p) if p.exists() else None


# ---------------------------------------------------------------------------
def fig8_grouping_vs_controls():
    """Does grouping genes, or patches, beat a control with no biology in it?"""
    t15, t17 = _read("T15_pathway_score_panel.csv"), _read("T17_wsi_pooling_baseline.csv")
    if t15 is None:
        print("  F8 skipped (needs T15)"); return
    d = t15.sort_values("ridge_cox_pca_c")
    rand = float(d.loc[d.resource == "random_sets", "ridge_cox_pca_c"].iloc[0])
    raw = float(d.loc[d.resource == "raw_genes", "ridge_cox_pca_c"].iloc[0])

    fig, ax = plt.subplots(figsize=(B.THESIS_WIDTH_IN - 1.0, 3.4))
    y = np.arange(len(d))
    for yi, r in zip(y, d.itertuples()):
        ctrl = r.resource in ("random_sets", "raw_genes")
        col = C["muted"] if ctrl else (C["gene"] if r.resource == "c1_positional" else C["full"])
        ax.plot([r.ridge_cox_pca_c - r.ridge_cox_pca_se, r.ridge_cox_pca_c + r.ridge_cox_pca_se],
                [yi, yi], color=col, lw=2, alpha=0.5, solid_capstyle="round")
        ax.plot(r.ridge_cox_pca_c, yi, "o" if not ctrl else "D", ms=6.5, color=col,
                mec="white", mew=1.2, zorder=3)
    ax.axvline(rand, color=C["ink"], lw=1.1, ls="--", zorder=0)
    ax.annotate("random gene sets", (rand, len(d) - 0.4), fontsize=7, color=C["ink"],
                ha="center", va="bottom")
    ax.set_yticks(y)
    ax.set_yticklabels([r.replace("_", " ") for r in d.resource], fontsize=7, color=C["body"])
    ax.set_xlabel("Concordance index (5-fold CV, mean \u00b1 SE)", color=C["body"])
    ax.grid(axis="x", color=C["grid"], lw=0.8); ax.set_axisbelow(True)
    ax.tick_params(left=False)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    # The title asserted a universal negative that this figure's own data refutes: ten of the
    # sixteen resource means sit to the right of the random-set line. What is true is that
    # none of the ten survives correction across the family.
    n_above = int((d.ridge_cox_pca_c > rand).sum()) if hasattr(d, "ridge_cox_pca_c") else 0
    ax.set_title("Concordance of sixteen pathway resources against two controls",
                 loc="left", fontweight="bold", pad=12)
    note = (f"Diamonds are controls. Raw genes {raw:.3f}, random sets {rand:.3f}; the two "
            f"differ by +0.001 (p = 0.94), so grouping alone buys nothing measurable. "
            f"{n_above} of 16 resources sit above the random line and none survives "
            f"correction across the family (smallest Holm p = 0.24). Cytobands "
            f"(c1 positional) group genes by chromosomal address and carry no pathway "
            f"biology; theirs is the only nominal difference (-0.074, p = 0.015 "
            f"uncorrected). Bars are ±1 SE across folds and describe each resource's "
            f"fold-to-fold spread, not the uncertainty of any difference.")
    if t17 is not None:
        mp = float(t17.loc[t17.features == "mean_pool", "ridge_cox_pca_c"].iloc[0])
        note += f" On the image side, mean pooling reaches {mp:.3f}."
    footnote(fig, ax, note)
    B.save(fig, "F8_grouping_vs_controls")


# ---------------------------------------------------------------------------
def _km(t, e):
    """Kaplan-Meier estimate. Written out rather than imported to avoid a dependency."""
    order = np.argsort(t)
    t, e = np.asarray(t)[order], np.asarray(e)[order]
    times, surv, n, s = [0.0], [1.0], len(t), 1.0
    for i, ti in enumerate(t):
        at_risk = n - i
        if e[i] and at_risk > 0:
            s *= (1 - 1 / at_risk)
            times.append(ti); surv.append(s)
    return np.array(times), np.array(surv)


def _logrank(t, e, g):
    """Two-group log-rank, returned as a chi-squared statistic and p-value."""
    from scipy import stats
    t, e, g = np.asarray(t), np.asarray(e), np.asarray(g)
    ev = np.unique(t[e == 1])
    O = Ex = V = 0.0
    for ti in ev:
        n1 = (t[g == 1] >= ti).sum(); n0 = (t[g == 0] >= ti).sum(); n = n1 + n0
        d1 = ((t[g == 1] == ti) & (e[g == 1] == 1)).sum()
        d = ((t == ti) & (e == 1)).sum()
        if n < 2 or d == 0:
            continue
        O += d1; Ex += d * n1 / n
        V += d * (n1 / n) * (1 - n1 / n) * (n - d) / (n - 1)
    chi = (O - Ex) ** 2 / V if V > 0 else np.nan
    return chi, float(stats.chi2.sf(chi, 1)) if np.isfinite(chi) else np.nan


def fig12_kaplan_meier(run_dir):
    """Risk-stratified survival curves: does the model separate patients at all?"""
    files = sorted((Path(run_dir) / "evaluation").glob("predictions_fold_*.csv"))
    if not files:
        print("  F15 skipped (no predictions found)"); return
    # Tertiles are assigned WITHIN each fold, then pooled. Each fold is scored by its own
    # checkpoint and the risk scores carry a fold-specific location and scale, so splitting
    # pooled raw scores at global tertiles mixes five different offsets. Done that way the
    # curves came out flat and slightly inverted (log-rank p = 0.51) on a model with a
    # concordance index of 0.60, which is not a coherent pair of results.
    parts = []
    for f in files:
        s_ = pd.read_csv(f)
        s_["tertile"] = pd.qcut(s_.risk_score, 3, labels=[0, 1, 2]).astype(int)
        parts.append(s_)
    d = pd.concat(parts, ignore_index=True)

    fig, ax = plt.subplots(figsize=(B.THESIS_WIDTH_IN - 1.4, 2.7))
    cols = [C["full"], C["muted"], C["gene"]]
    for k, lab in zip([0, 1, 2], ["low risk", "middle", "high risk"]):
        s = d[d.tertile == k]
        x, y = _km(s.survival_time.values, s.event.values)
        ax.step(x, y, where="post", color=cols[k], lw=1.8, label=f"{lab} (n={len(s)})")
    hi, lo = d[d.tertile == 2], d[d.tertile == 0]
    tt = np.r_[hi.survival_time.values, lo.survival_time.values]
    ee = np.r_[hi.event.values, lo.event.values]
    gg = np.r_[np.ones(len(hi)), np.zeros(len(lo))]
    chi, p = _logrank(tt, ee, gg)
    ax.set_xlabel("months", color=C["body"]); ax.set_ylabel("survival", color=C["body"])
    ax.set_ylim(0, 1.02)
    ax.grid(color=C["grid"], lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, fontsize=7.5, loc="upper right")
    ax.set_title("Risk stratification by predicted score", loc="left",
                 fontweight="bold", pad=12)
    footnote(fig, ax, f"Risk tertiles assigned within each fold, then pooled. "
                          f"High versus low risk, log-rank chi-squared = {chi:.1f}, "
                          f"p = {p:.2g}.", fontsize=7)
    B.save(fig, "F15_kaplan_meier")


# ---------------------------------------------------------------------------
def _curve(log):
    tr, va, ep = [], [], []
    rx = re.compile(r"Epoch\s+(\d+)/\d+ \| Train Loss: [\d.]+, C-idx: ([\d.]+) \| "
                    r"Val Loss: [\d.]+, C-idx: ([\d.]+)")
    for line in Path(log).read_text(encoding="utf8", errors="ignore").splitlines():
        m = rx.search(line)
        if m:
            e = int(m.group(1))
            if e == 1 and ep:
                break                                   # first fold only
            ep.append(e); tr.append(float(m.group(2))); va.append(float(m.group(3)))
    return np.array(ep), np.array(tr), np.array(va)


def fig13_training_curves(released_log, corrected_log):
    if not (Path(released_log).exists() and Path(corrected_log).exists()):
        print("  F16 skipped (need both training logs)"); return
    fig, axes = plt.subplots(1, 2, figsize=(B.THESIS_WIDTH_IN - 0.6, 2.5), sharey=True)
    for ax, log, title in [(axes[0], released_log, "released config, lr 1e-5"),
                           (axes[1], corrected_log, "paper config, lr 1e-4")]:
        e, tr, va = _curve(log)
        ax.plot(e, tr, color=C["muted"], lw=1.6, label="training")
        ax.plot(e, va, color=C["gene"], lw=1.6, label="validation")
        ax.axhline(0.5, color=C["grid"], lw=1, ls=":", zorder=0)
        ax.set_title(title, loc="left", fontweight="bold", fontsize=8.5, pad=8)
        ax.set_xlabel("epoch", color=C["body"])
        ax.grid(color=C["grid"], lw=0.8); ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("C-index", color=C["body"])
    axes[0].legend(frameon=False, fontsize=7.5, loc="lower right")
    # The caption used to end "It sits below the validation curve, which no genuine measure
    # of fit can do." That inference is wrong: a training metric can legitimately sit below
    # a validation metric when dropout is active during the training pass and not during
    # evaluation, when the optimiser is still updating within the epoch being scored, and
    # when the two are computed under different protocols -- all three hold here. The
    # ordering is therefore uninformative, which is a weaker and correct statement.
    fig.subplots_adjust(bottom=0.30)
    footnote(fig, axes[0],
             "Genomics-only branch, fold 0. The training curve is accumulated across an epoch "
             "with dropout active while the optimiser updates after every patient, whereas "
             "validation is evaluated on a fixed checkpoint with dropout off. The two are "
             "therefore not comparable measures of fit and their ordering carries no "
             "information; the panels are shown only to illustrate the two optimisation "
             "schedules.",
             )
    B.save(fig, "F16_training_curves")


def main():
    B.CAPTIONS.clear()
    fig8_grouping_vs_controls()

    gene_paper = next((p.parent for p in (PP / "sweep" / "s25_paper_geneonly").rglob("summary.json")), None)
    gene_old = next((p.parent for p in (PP / "gene_only").rglob("summary.json")), None)
    if gene_paper:
        fig12_kaplan_meier(gene_paper)
        if gene_old:
            fig13_training_curves(gene_old / "training_log.txt", gene_paper / "training_log.txt")

    lines = ["# Figure captions, diagnostics", ""]
    for name, c in sorted(B.CAPTIONS.items()):
        lines += [f"**{c['title']}**  ", f"`{name}.pdf`  "] + [f"{n}  " for n in c["notes"]] + [""]
    (B.FIGURES / "captions_diagnostics.md").write_text("\n".join(lines), encoding="utf8")

    import pypdf
    for n in sorted(B.CAPTIONS):
        mb = pypdf.PdfReader(str(B.FIGURES / f"{n}.pdf")).pages[0].mediabox
        print(f"  {n:30} {float(mb.width)*25.4/72:6.1f} x {float(mb.height)*25.4/72:5.1f} mm")


if __name__ == "__main__":
    main()
