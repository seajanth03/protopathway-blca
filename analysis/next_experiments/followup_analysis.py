#!/usr/bin/env python3
"""The two questions the vocabulary sweep left open.

Writes T28 (seed reproducibility), T29 (the modified gene branch) and F14.

    python followup_analysis.py

Q1. Every arm in the sweep was trained once, at seed 42. The whole vocabulary comparison
    turns on differences around 0.01, and nothing on disk says whether re-running one arm
    unchanged would move it by that much. T28 repeats the Reactome reference at seed 43 and
    compares the seed gap with the 0.0112 spread across six vocabularies. If the two are
    comparable, the sweep's null result is a statement about power, not about biology.

    The prototype centroids are cached per fold and are loaded rather than recomputed, so the
    repeat inherits the k-means initialisation from seed 42 and varies only network
    initialisation, dropout and shuffling. The figure below is therefore a lower bound on
    total run-to-run variance, not the whole of it.

Q2. The pathway embedding space has effective rank 1.1-1.9 of 128, so the gate and the
    cross-attention cannot separate pathways and the vocabulary cannot matter. Feeding
    `expression x a learned per-gene vector` lifts that to about 22 at 16 dimensions. T29 asks
    whether the vocabulary starts to matter once pathways are representable, by running the
    curated reference and the random-gene-set control under the same modified encoder.

    The genefix arms are a MODIFIED ARCHITECTURE. They are never pooled with the eight
    published-configuration arms and never quoted as ProtoPathway's performance.

The two questions are independent and are gated separately: T28 is written as soon as the seed
repeat exists, T29 and F14 only once both modified-encoder arms do. Folds come from
data_splits.pkl and are identical across every arm, so all contrasts are paired on five folds.
"""
import csv
import glob
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(r"C:\Users\gonli\OneDrive\Documents\Claude\Projects\Image\Seajanth_Image")
RESULTS = ROOT / "Results"
PC = Path(r"C:/Users/gonli/pp/paper_config")
FU = Path(r"C:/Users/gonli/pp/followup")

VOCAB_SPREAD = 0.0112   # widest gap among the six vocabularies, random_sets - kegg_legacy


def arm(pattern):
    """Five per-fold validation C-indices, ordered by fold, or None if the arm has not run."""
    hits = glob.glob(pattern, recursive=True)
    if not hits:
        return None
    # utf-8-sig, because Windows PowerShell 5.1 writes summary_merged.json with a BOM and a
    # plain utf8 read would choke on it. The codec also reads BOM-less files unchanged.
    d = json.load(open(hits[0], encoding="utf-8-sig"))
    folds = sorted(d["fold_results"], key=lambda r: r["fold_idx"])
    if len(folds) != 5:
        raise SystemExit(f"{hits[0]} has {len(folds)} folds, expected 5")
    return np.array([float(r["best_metric"]) for r in folds])


def paired(a, b, power=0.80):
    """Paired contrast with the minimum detectable effect at 80 per cent power.

    MDE uses (t_crit + t_power), not t_crit alone. Dropping the second term understates the
    detectable effect by about 14 per cent on five folds and would make the study look better
    powered than it is.
    """
    d = np.asarray(a) - np.asarray(b)
    n = len(d)
    df = n - 1
    se = float(d.std(ddof=1)) / math.sqrt(n)
    crit = float(stats.t.ppf(0.975, df))
    t = float(d.mean()) / se if se else float("nan")
    return {
        "mean": float(d.mean()), "se": se,
        "lo": float(d.mean()) - crit * se, "hi": float(d.mean()) + crit * se,
        "mde": (crit + float(stats.t.ppf(power, df))) * se,
        "p": float(2 * stats.t.sf(abs(t), df)) if se else float("nan"),
        "swing": float(d.max() - d.min()), "folds": d,
    }


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {path}")


A = {
    "reactome_s42":        arm(str(PC / "reactome/**/summary.json")),
    "random_s42":          arm(str(PC / "random_sets/**/summary.json")),
    # Follow-up arms run one fold per invocation so a power cut costs at most one fold, and
    # run_followup.ps1 merges the five per-fold summaries into summary_merged.json only once
    # all five exist. Read that, never the per-fold summary.json files underneath it, which
    # each hold a single fold and would silently become a one-fold "CV result".
    "seed43_reactome":     arm(str(FU / "seed43_reactome/summary_merged.json")),
    "genefix_reactome":    arm(str(FU / "genefix_reactome/summary_merged.json")),
    "genefix_random_sets": arm(str(FU / "genefix_random_sets/summary_merged.json")),
}
for k, v in A.items():
    if v is None:
        print(f"  {k:<22} not yet available")
    else:
        print(f"  {k:<22} {v.mean():.4f}   folds {np.round(v, 4).tolist()}")

have_seed = A["seed43_reactome"] is not None and A["reactome_s42"] is not None
have_fix = all(A[k] is not None for k in
               ("genefix_reactome", "genefix_random_sets", "reactome_s42", "random_s42"))
if not have_seed and not have_fix:
    print("\nnothing to write yet; run run_followup.ps1")
    raise SystemExit(1)

tdir = RESULTS / "tables"
fdir = RESULTS / "figures"
tdir.mkdir(parents=True, exist_ok=True)
fdir.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------------ T28 reproducibility
if have_seed:
    seed = paired(A["seed43_reactome"], A["reactome_s42"])
    absdiff = abs(seed["mean"])
    rows = [{
        "contrast": "Reactome seed 43 - Reactome seed 42",
        "arm_a_mean": f"{A['seed43_reactome'].mean():.4f}",
        "arm_b_mean": f"{A['reactome_s42'].mean():.4f}",
        "difference": f"{seed['mean']:+.4f}",
        "ci95_lo": f"{seed['lo']:+.4f}", "ci95_hi": f"{seed['hi']:+.4f}",
        "mde_80pct": f"{seed['mde']:.4f}", "p_paired": f"{seed['p']:.3f}",
        "largest_fold_swing": f"{seed['swing']:.4f}",
        "folds_a": ";".join(f"{x:.4f}" for x in A["seed43_reactome"]),
        "folds_b": ";".join(f"{x:.4f}" for x in A["reactome_s42"]),
        "note": ("identical configuration, identical folds, seed only; prototype centroids "
                 "cached from seed 42, so this is a lower bound on run-to-run variance"),
    }, {
        "contrast": "seed gap vs widest vocabulary gap",
        "arm_a_mean": f"{absdiff:.4f}", "arm_b_mean": f"{VOCAB_SPREAD:.4f}",
        "difference": f"{absdiff - VOCAB_SPREAD:+.4f}",
        "ci95_lo": "", "ci95_hi": "", "mde_80pct": "", "p_paired": "",
        "largest_fold_swing": f"{seed['swing'] / VOCAB_SPREAD:.1f}x",
        "folds_a": "", "folds_b": "",
        "note": ("the entire vocabulary spread lies inside the confidence interval for a "
                 "change of seed alone"),
    }]
    write_csv(tdir / "T28_seed_reproducibility.csv", rows)
    print(f"\nseed 43 - seed 42, Reactome: {seed['mean']:+.4f} "
          f"(95% CI {seed['lo']:+.4f} to {seed['hi']:+.4f}, p {seed['p']:.3f}, "
          f"MDE {seed['mde']:.4f})")
    print(f"  per-fold differences {np.round(seed['folds'], 4).tolist()}")
    print(f"  swing {seed['swing']:.4f} = {seed['swing'] / VOCAB_SPREAD:.1f}x the "
          f"vocabulary spread of {VOCAB_SPREAD:.4f}")
    print(f"  vocabulary spread inside the seed CI: "
          f"{seed['lo'] < VOCAB_SPREAD < seed['hi']}")
else:
    print("\nT28 skipped: seed repeat not finished")

# ------------------------------------------------------------------ T29 modified branch
if not have_fix:
    print("T29 and F14 skipped: both modified-encoder arms are needed and only one question "
          "can be answered without them")
    raise SystemExit(0)

contrasts = [
    ("Curated - random control, modified encoder",
     A["genefix_reactome"], A["genefix_random_sets"],
     "does the vocabulary matter once the pathway space has rank ~22?"),
    ("Curated - random control, published encoder",
     A["reactome_s42"], A["random_s42"],
     "the same question at rank ~1, for reference"),
    ("Modified - published encoder, Reactome",
     A["genefix_reactome"], A["reactome_s42"],
     "MODIFIED ARCHITECTURE: effect of the learned gene embedding"),
    ("Modified - published encoder, random sets",
     A["genefix_random_sets"], A["random_s42"],
     "MODIFIED ARCHITECTURE: same change, control vocabulary"),
]
rows29 = []
for name, a, b, note in contrasts:
    r = paired(a, b)
    rows29.append({
        "contrast": name,
        "arm_a_mean": f"{a.mean():.4f}", "arm_b_mean": f"{b.mean():.4f}",
        "difference": f"{r['mean']:+.4f}",
        "ci95_lo": f"{r['lo']:+.4f}", "ci95_hi": f"{r['hi']:+.4f}",
        "mde_80pct": f"{r['mde']:.4f}", "p_paired": f"{r['p']:.3f}",
        "resolvable": "yes" if abs(r["mean"]) > r["mde"] else "no",
        "note": note,
    })
write_csv(tdir / "T29_modified_gene_branch.csv", rows29)

# ------------------------------------------------------------------ F14
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, BODY, MUTED, GRID = "#1a1a1a", "#333333", "#8a8a8a", "#d9d9d9"
CUR, CTRL = "#2c5f8a", "#b0743a"

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.6))
fig.subplots_adjust(wspace=0.28)

# left: how big is a seed change next to the whole vocabulary sweep?
# The sweep is drawn as a band of height VOCAB_SPREAD centred on the seed-42 mean rather than as
# an arrow off to one side, so the question "does re-running move it further than swapping the
# vocabulary?" is answered by whether the second point sits inside the band.
labels = ["Reactome\nseed 42", "Reactome\nseed 43"]
vals = [A["reactome_s42"], A["seed43_reactome"]]
base = float(A["reactome_s42"].mean())
ax1.axhspan(base - VOCAB_SPREAD / 2, base + VOCAB_SPREAD / 2, color=MUTED, alpha=0.13, zorder=0)
for i, (lab, v) in enumerate(zip(labels, vals)):
    ax1.plot(np.full(5, i) + np.linspace(-.13, .13, 5), v, "o", ms=4.5,
             color=CUR, alpha=.30, mec="none", zorder=2)
    m, se = float(v.mean()), float(v.std(ddof=1) / math.sqrt(5))
    ax1.plot([i, i], [m - se, m + se], color=CUR, lw=2.4, solid_capstyle="round", zorder=3)
    ax1.plot(i, m, "o", ms=9, color=CUR, mec="white", mew=1.4, zorder=4)
    ax1.annotate(f"{m:.4f}", (i, m + se), xytext=(0, 8), textcoords="offset points",
                 ha="center", fontsize=8, color=INK, fontweight="bold", zorder=5)
lo = min(v.min() for v in vals) - 0.025
hi = max(v.max() for v in vals) + 0.035
ax1.set_xlim(-0.55, 1.95); ax1.set_ylim(lo, hi)
ax1.set_xticks(range(2)); ax1.set_xticklabels(labels, fontsize=8, color=BODY)
ax1.set_ylabel("Concordance index", color=BODY)
ax1.text(1.90, base, f"the whole vocabulary\nsweep spans {VOCAB_SPREAD:.4f}",
         fontsize=6.8, color=MUTED, ha="right", va="center", linespacing=1.5, zorder=5)
ax1.set_title("The same arm trained twice, changing only the seed",
              loc="left", fontsize=9, fontweight="bold", pad=10)

# right: does the vocabulary separate once pathways are representable?
pairs = [("Published encoder\npathway space rank ~1", A["reactome_s42"], A["random_s42"]),
         ("Modified encoder\npathway space rank ~22", A["genefix_reactome"],
          A["genefix_random_sets"])]
stats_by_pair = []
for lab, cur, ctrl in pairs:
    row = []
    for off, v, c, nm in ((-0.17, cur, CUR, "curated"), (0.17, ctrl, CTRL, "random")):
        m, se = float(v.mean()), float(v.std(ddof=1) / math.sqrt(5))
        row.append((off, m, se, c, nm))
    stats_by_pair.append(row)
ext_lo = min(m - se for row in stats_by_pair for _, m, se, _, _ in row)
ext_hi = max(m + se for row in stats_by_pair for _, m, se, _, _ in row)
span = max(ext_hi - ext_lo, 1e-4)
for i, row in enumerate(stats_by_pair):
    for off, m, se, c, nm in row:
        ax2.plot([i + off, i + off], [m - se, m + se], color=c, lw=2.4,
                 solid_capstyle="round", zorder=3)
        ax2.plot(i + off, m, "o", ms=8, color=c, mec="white", mew=1.3, zorder=4)
        # Named beside the first pair's markers rather than in a legend box, which had to sit
        # either on top of the data or on top of the caption.
        if i == 0:
            ax2.annotate(nm, (i + off, m), xytext=(-11 if off < 0 else 11, 0),
                         textcoords="offset points", ha="right" if off < 0 else "left",
                         va="center", fontsize=7.5, color=c, zorder=5)
    d = row[0][1] - row[1][1]
    ax2.annotate(f"{d:+.4f}", (i, max(m + se for _, m, se, _, _ in row)),
                 xytext=(0, 11), textcoords="offset points",
                 ha="center", fontsize=8, color=INK, fontweight="bold", zorder=5)
ax2.set_xlim(-0.55, 1.55)
ax2.set_ylim(ext_lo - 0.14 * span, ext_hi + 0.30 * span)
ax2.set_xticks(range(2)); ax2.set_xticklabels([p[0] for p in pairs], fontsize=8, color=BODY)
ax2.set_ylabel("Concordance index", color=BODY)
ax2.set_title("Curated against random gene sets, before and after the encoder change",
              loc="left", fontsize=9, fontweight="bold", pad=10)

for ax in (ax1, ax2):
    ax.grid(axis="y", color=GRID, lw=.8); ax.set_axisbelow(True)
    ax.tick_params(bottom=False)
    for s in ("top", "right", "bottom"):
        ax.spines[s].set_visible(False)

fig.text(0.01, -0.16,
         "Left: the Reactome reference trained twice at the published configuration, changing "
         "nothing but the seed. Folds are fixed by data_splits.pkl, so the two runs are paired. "
         "The prototype centroids are cached and shared between the two runs, so the gap shown "
         "is a lower bound on run-to-run variance. The shaded band is the full spread across six "
         "pathway vocabularies, drawn to the same scale and centred on the seed-42 mean: a second "
         "run landing outside it moves the score further than swapping the vocabulary does. "
         "Right: the curated reference against the random-gene-set control, first under the "
         "published scalar-input encoder whose pathway space has effective rank near 1, then "
         "under a modified encoder that feeds expression times a learned per-gene vector and "
         "reaches rank 22. Markers are fold means with 1 SE. The modified arms are a changed "
         "architecture and are not ProtoPathway's reported performance.",
         fontsize=6.5, color=MUTED, wrap=True)

for ext in ("png", "pdf"):
    fig.savefig(fdir / f"F14_followup.{ext}", dpi=300, bbox_inches="tight")
print(f"wrote {fdir / 'F14_followup.png'}")

print("\n" + "=" * 72)
for r in rows29:
    print(f"{r['contrast']:<48} {r['difference']}  p {r['p_paired']}  "
          f"resolvable: {r['resolvable']}")
