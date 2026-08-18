#!/usr/bin/env python3
"""
What the attention weights contain: selectivity and cross-fold stability, per vocabulary.

    python attention_diagnostics.py --out ../../../Results

WHY THIS EXISTS
---------------
The manuscript's Table 11 and Figure 9 report six diagnostics per arm -- peak-over-uniform
pathway gate, max-over-min, cross-modal attention entropy as a fraction of log(P), mean
Spearman agreement between folds, and mean top-20 overlap -- and no script in the project
computed any of them. The numbers turn out to be correct, but a table nobody can regenerate
cannot be updated when an arm is retrained, and its figure had to be redrawn by hand, which
is how Figure 9's category labels came to overlap each other.

Everything here is read from the attention dumps the evaluation pass already writes:

    <run>/evaluation/attention_fold_<k>/attention_weights.pkl
      pathway_importance      [n_patients, P]
      cross_modal_attention   [n_patients, 16, P]
      fusion_gate_weights     [n_patients, 16]

INTERPRETATION
--------------
These are interpretability diagnostics, not evidence about pathway biology. A flat gate and
unstable rankings say the model does not discriminate strongly between pathway tokens; they
do not say the pathways carry nothing. Section 6 tests that separately.

The entropy column is reported against log(P), so it is comparable across vocabularies of
different size. The overlap column is NOT compared against a chance expectation, because no
chance-overlap test was performed; the expected overlap of two independent top-20 draws from
P pathways is 400/P (0.6 at P = 662), which is printed alongside for orientation only.
"""

import argparse
import pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "Results"))
import build_results as B                                        # noqa: E402

C = B.C
PP = Path("C:/Users/gonli/pp")

ARMS = [
    ("reactome", "Reactome + Hallmark", C["full"]),
    ("kegg_medicus", "KEGG MEDICUS", C["full"]),
    ("biocarta", "BioCarta", C["full"]),
    ("c1_positional", "C1 positional", C["shuffled"]),
    ("random_sets", "Random gene sets", C["shuffled"]),
]


def fold_files(arm):
    d = PP / "paper_config" / arm
    if not d.is_dir():
        return []
    runs = sorted(d.glob("*/evaluation"))
    if not runs:
        return []
    return sorted(runs[-1].glob("attention_fold_*/attention_weights.pkl"),
                  key=lambda p: int(p.parent.name.rsplit("_", 1)[1]))


def fold_stats(path):
    d = pickle.load(open(path, "rb"))
    a = d["attention_outputs"]
    imp = np.asarray(a["pathway_importance"], float)             # [n, P]
    cma = np.asarray(a["cross_modal_attention"], float)          # [n, 16, P]
    mean_imp = imp.mean(axis=0)
    P = mean_imp.size

    # The gate is compared with a uniform gate of 1/P, so it must be on the simplex.
    # Normalising here rather than assuming it keeps the ratio meaningful if the dump ever
    # stores unnormalised scores.
    g = mean_imp / mean_imp.sum() if mean_imp.sum() > 0 else mean_imp
    peak_over_uniform = float(g.max() * P)
    max_over_min = float(g.max() / g.min()) if g.min() > 0 else float("inf")

    # Entropy of each prototype's distribution over pathways, as a percentage of the
    # uniform maximum log(P). Averaged over patients and the 16 prototypes.
    w = cma / np.clip(cma.sum(axis=-1, keepdims=True), 1e-12, None)
    ent = -(w * np.log(np.clip(w, 1e-12, None))).sum(axis=-1)
    entropy_pct = float(100 * ent.mean() / np.log(P))
    return {"P": P, "mean_importance": mean_imp,
            "peak_over_uniform": peak_over_uniform, "max_over_min": max_over_min,
            "entropy_pct": entropy_pct}


def arm_stats(arm):
    files = fold_files(arm)
    if len(files) < 2:
        return None
    per = [fold_stats(f) for f in files]
    P = per[0]["P"]
    imps = [s["mean_importance"] for s in per]

    pairs, overlaps = [], []
    for i in range(len(imps)):
        for j in range(i + 1, len(imps)):
            pairs.append(float(stats.spearmanr(imps[i], imps[j]).statistic))
            ti = set(np.argsort(imps[i])[-20:])
            tj = set(np.argsort(imps[j])[-20:])
            overlaps.append(len(ti & tj))
    return {
        "arm": arm, "pathways": P, "n_folds": len(per),
        "peak_over_uniform": float(np.mean([s["peak_over_uniform"] for s in per])),
        "max_over_min": float(np.mean([s["max_over_min"] for s in per])),
        "cross_modal_entropy_pct": float(np.mean([s["entropy_pct"] for s in per])),
        "fold_agreement_spearman": float(np.mean(pairs)),
        "n_fold_pairs_negative": int(sum(1 for x in pairs if x < 0)),
        "n_fold_pairs": len(pairs),
        "top20_overlap": float(np.mean(overlaps)),
        "top20_overlap_if_independent": round(400 / P, 2),
        "_pairs": pairs,
    }


def figure(rows, out_dir):
    # Two panels each carry a y-axis label and a left-aligned title, both fixed in points.
    # At the default spacing the right panel's y-label lands on the left panel's bars and
    # the two titles run into each other, so the gap is set explicitly rather than left to
    # the default 0.2.
    fig, axes = plt.subplots(1, 2, figsize=(B.THESIS_WIDTH_IN + 1.6, 3.3))
    fig.subplots_adjust(wspace=0.42)
    labels = [lab for k, lab, _ in ARMS if any(r["arm"] == k for r in rows)]
    cols = [c for k, _, c in ARMS if any(r["arm"] == k for r in rows)]
    order = [next(r for r in rows if r["arm"] == k) for k, _, _ in ARMS
             if any(r["arm"] == k for r in rows)]

    ax = axes[0]
    x = np.arange(len(order))
    w = 0.38
    for i, (r, col) in enumerate(zip(order, cols)):
        ax.bar(i - w / 2, r["peak_over_uniform"], w, color=col, zorder=2)
        ax.bar(i + w / 2, r["max_over_min"], w, color=col, alpha=0.45, zorder=2)
        ax.annotate(f"{r['peak_over_uniform']:.2f}", (i - w / 2, r["peak_over_uniform"]),
                    textcoords="offset points", xytext=(0, 3), ha="center", fontsize=6.5,
                    color=C["body"])
        ax.annotate(f"{r['max_over_min']:.2f}", (i + w / 2, r["max_over_min"]),
                    textcoords="offset points", xytext=(0, 3), ha="center", fontsize=6.5,
                    color=C["muted"])
    ax.axhline(1.0, color=C["ink"], ls="--", lw=1.1, zorder=1)
    ax.annotate("a uniform gate", (-0.42, 1.0), textcoords="offset points",
                xytext=(0, 4), ha="left", fontsize=7, color=C["ink"])
    ax.set_ylabel("Ratio to a uniform gate", color=C["body"])
    ax.set_ylim(0.9, max(r["max_over_min"] for r in order) * 1.14)
    ax.set_title("The pathway gate is close to uniform", loc="left", fontweight="bold",
                 pad=8, fontsize=8.5)
    ax.set_xticks(x)
    B_fit(ax, labels)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(facecolor=C["muted"], label="peak / uniform"),
                       Patch(facecolor=C["muted"], alpha=0.45, label="max / min")],
              frameon=False, fontsize=7, loc="upper left")

    ax = axes[1]
    for i, (r, col) in enumerate(zip(order, cols)):
        jitter = np.linspace(-0.16, 0.16, len(r["_pairs"]))
        ax.plot(i + jitter, r["_pairs"], "o", ms=4.5, color=col, alpha=0.55, zorder=2)
        m = float(np.mean(r["_pairs"]))
        ax.plot([i - 0.26, i + 0.26], [m, m], color=C["ink"], lw=2.4, zorder=3)
        # Centred above the bar, not beside it: every mean sits near -0.1, so a label placed
        # to the right ran into the neighbouring category's bar. A white halo keeps it
        # readable where a fold-pair point happens to sit behind it.
        ax.annotate(f"{m:+.2f}", (i, m), textcoords="offset points", xytext=(0, 7),
                    ha="center", va="bottom", fontsize=7, fontweight="bold", color=C["ink"],
                    zorder=4,
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
    ax.axhline(0, color=C["ink"], ls="--", lw=1.1, zorder=1)
    ax.set_ylim(-1.05, 1.05)
    ax.set_ylabel("Spearman correlation between folds", color=C["body"])
    ax.set_title("Folds disagree about which pathways matter", loc="left",
                 fontweight="bold", pad=8, fontsize=8.5)
    ax.set_xticks(x)
    B_fit(ax, labels)

    for a in axes:
        a.grid(axis="y", color=C["grid"], lw=0.7)
        a.set_axisbelow(True)
        for s in ("top", "right"):
            a.spines[s].set_visible(False)

    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    low = min(min(t.get_window_extent(r).y0 for t in a.get_xticklabels() if t.get_text())
              for a in axes) / fig.bbox.height
    fig.text(0.012, low - 0.045,
             "Left: mean pathway importance relative to a uniform gate of 1/P, averaged over "
             "folds; a selective gate would sit far above 1.\nRight: each point is one of the "
             "ten pairs of folds, correlating one fold's pathway importance ranking against "
             "another's, with the bar at\nthe mean. Values scatter about zero and are negative "
             "more often than not, so the ranking a reader would quote from one fold\nis not "
             "the ranking another fold produces. These are model-derived diagnostics of "
             "selectivity and stability, not evidence\nabout pathway biology.",
             fontsize=6.6, color=C["muted"], linespacing=1.5, va="top")
    B.save(fig, "FD_attention")


def B_fit(ax, labels):
    """Rotate category labels only if the horizontal layout would collide."""
    fig = ax.figure
    fig.canvas.draw()
    ax.set_xticklabels(labels, fontsize=7.5)
    r = fig.canvas.get_renderer()
    widest = max(t.get_window_extent(r).width for t in ax.get_xticklabels())
    slot = ax.get_window_extent().width / max(len(labels), 1)
    if widest > slot * 0.92:
        ax.set_xticklabels(labels, fontsize=7.5, rotation=28, ha="right",
                           rotation_mode="anchor")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="../../../Results")
    args = ap.parse_args()

    rows = []
    for arm, label, _ in ARMS:
        s = arm_stats(arm)
        if s is None:
            print(f"  {arm:16} no attention dumps, skipped")
            continue
        rows.append(s)
        print(f"  {label:22} P={s['pathways']:5d}  peak/uniform={s['peak_over_uniform']:.2f}  "
              f"max/min={s['max_over_min']:.2f}  entropy={s['cross_modal_entropy_pct']:.2f}%  "
              f"fold rho={s['fold_agreement_spearman']:+.2f} "
              f"({s['n_fold_pairs_negative']}/{s['n_fold_pairs']} negative)  "
              f"top20={s['top20_overlap']:.1f}/20")
    if not rows:
        print("no attention dumps found under paper_config/*/evaluation/attention_fold_*/")
        return

    out = Path(args.out).resolve() / "tables" / "T34_attention_diagnostics.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_")}
                  for r in rows]).to_csv(out, index=False)
    print(f"\nwrote {out}")
    figure(rows, args.out)


if __name__ == "__main__":
    main()
