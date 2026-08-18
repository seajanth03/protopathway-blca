#!/usr/bin/env python3
"""
Regenerate every results table and figure for the ProtoPathway TCGA-BLCA study.

Everything in Results/tables and Results/figures is DERIVED. Do not hand-edit those
files; change this script or results_master.json and re-run:

    python build_results.py

New arms are picked up automatically. After any training run finishes, this script
scans C:/Users/gonli/pp/<arm>/<run>/summary.json, merges anything it has not seen
into results_master.json, and rebuilds. So the workflow after wave 2 is just:

    python build_results.py

Requires: pandas, numpy, matplotlib, scipy, openpyxl.
"""

import argparse
import json
import math
import os
import shutil
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
MASTER = HERE / "results_master.json"
TABLES = HERE / "tables"
FIGURES = HERE / "figures"

# Where finished training runs land. Each is <PP_ROOT>/<arm>/<run_dir>/summary.json
PP_ROOT = Path(os.environ.get("PP_ROOT", "C:/Users/gonli/pp"))

# Run directories are named <arm>/<...>_YYYYMMDD_HHMMSS. Folder names are lowercase,
# so the previous endswith(("_OS","_DSS","_PFI")) test never matched and every finished
# arm was re-absorbed under a second, wrongly-endpointed key -- filing DSS and PFI runs
# as overall survival. An explicit map removes the guesswork; anything not listed is
# skipped with a warning rather than silently invented.
ARM_DIR_TO_KEY = {
    "reactome":       "full_OS",
    "medicus":        "kegg_medicus_OS",
    "legacy":         "kegg_legacy_OS",
    "wsi_only":       "wsi_only_OS",
    "gene_only":      "gene_only_OS",
    "shuffled_genes": "shuffled_OS",
    "dss":            "full_DSS",
    "pfi":            "full_PFI",
    "wsi_only_dss":   "wsi_only_DSS",
    "wsi_only_pfi":   "wsi_only_PFI",
}

# Directories that are not training arms and must never be absorbed.
SKIP_DIRS = {"wsi_features_per_patient", "sweep", "_attic"}

N_FOLDS_EXPECTED = 5

# ---------------------------------------------------------------------------
# Thesis output settings. Figures are written as vector PDF for the thesis and
# PNG for slides. Width is set for a single-column A4 thesis with ~150 mm of text
# width; change THESIS_WIDTH_IN if the template differs.
# ---------------------------------------------------------------------------
THESIS_WIDTH_IN = 5.9        # 150 mm
THESIS_HALF_IN = 2.85        # side-by-side pairs
DPI_RASTER = 300             # print quality, not the 200 used before

# ---------------------------------------------------------------------------
# Palette. Validated with the dataviz palette checker (adjacent-pair order
# blue -> orange -> green -> purple passes lightness, chroma, CVD separation,
# normal-vision floor and 3:1 contrast). Every mark is also directly labelled,
# so colour is never the only identity channel.
# Ink colours match Lab_presentations/*.pptx so slides and thesis figures agree.
# ---------------------------------------------------------------------------
C = {
    "full":     "#2C7FB8",   # full model, genes + image
    "gene":     "#D2691E",   # gene branch
    "shuffled": "#3E9B4F",   # shuffled-gene control
    "wsi":      "#8B5CF6",   # image branch
    "ink":      "#161C24",
    "body":     "#1F2A36",
    "muted":    "#6A7684",
    "grid":     "#D8E0E8",
    "surface":  "#FFFFFF",
}
ARM_COLOR = {
    "full_OS": C["full"], "kegg_medicus_OS": C["full"], "kegg_legacy_OS": C["full"],
    "published_ckpt_OS": C["muted"], "full_DSS": C["full"], "full_PFI": C["full"],
    "wsi_only_OS": C["wsi"], "wsi_only_DSS": C["wsi"], "wsi_only_PFI": C["wsi"],
    "gene_only_OS": C["gene"],
    "shuffled_OS": C["shuffled"],
}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9,
    "axes.labelsize": 9, "axes.titlesize": 10,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "axes.edgecolor": C["grid"], "axes.labelcolor": C["body"],
    "xtick.color": C["muted"], "ytick.color": C["muted"],
    "axes.titlecolor": C["ink"], "figure.facecolor": C["surface"],
    "axes.facecolor": C["surface"], "savefig.facecolor": C["surface"],
    # Embed TrueType rather than Type 3, which many thesis submission systems
    # reject and which makes PDF text unsearchable.
    "pdf.fonttype": 42, "ps.fonttype": 42,
})

def crit(df):
    """Two-sided 95% t critical value. Previously a lookup table falling back to
    1.96, which silently produced a '95% CI' 54% too narrow for any arm that did
    not have exactly 5 folds (t(0.975, df=2) = 4.303, not 1.96)."""
    return float(stats.t.ppf(0.975, df)) if df > 0 else float("nan")


def mse(xs):
    xs = list(xs)
    m = float(np.mean(xs))
    se = float(np.std(xs, ddof=1) / math.sqrt(len(xs))) if len(xs) > 1 else 0.0
    return m, se


def paired(a, b, n_test_over_train=1 / 4):
    """Paired contrast a - b over matched folds, reported two ways.

    The naive columns (se, t, p, ci_lo, ci_hi) treat the five fold differences as
    independent replicates. They are not: the five training sets share 3/5 of their
    patients with one another, so the differences are positively correlated and the
    naive variance is biased downwards. Every naive quantity here is therefore NOMINAL --
    a descriptive summary of five numbers, not calibrated inference.

    The nb_* columns apply the Nadeau and Bengio (2003) correction for exactly this
    design, which the manuscript already cites but never applied:

        var_corrected = (1/k + n_test/n_train) * sum((d_i - dbar)^2) / (k - 1)

    At 5-fold CV n_test/n_train = 1/4, so the correction multiplies the variance by
    (0.2 + 0.25)/0.2 = 2.25 and widens every interval by exactly 1.5x. That is the
    honest width for a between-arm claim from this design; a contrast that is
    unresolved under the naive interval is more unresolved under this one, and one
    that looks resolved may not survive.

    Nadeau, C. and Bengio, Y. (2003) 'Inference for the generalization error',
    Machine Learning 52(3), 239-281.
    """
    if len(a) != len(b):
        raise ValueError(f"paired() needs matched folds, got {len(a)} and {len(b)}. "
                         f"zip() would have silently truncated to the shorter arm.")
    d = [x - y for x, y in zip(a, b)]
    m, se = mse(d)
    t = m / se if se else float("nan")
    # sf() rather than 1 - cdf(): same answer here, but it keeps precision in the
    # far tail instead of cancelling against 1.0.
    p = float(2 * stats.t.sf(abs(t), len(d) - 1)) if se else float("nan")
    k = crit(len(d) - 1)

    df = len(d) - 1
    var_d = float(np.var(d, ddof=1))
    nb_se = math.sqrt((1 / len(d) + n_test_over_train) * var_d) if df > 0 else 0.0
    nb_t = m / nb_se if nb_se else float("nan")
    nb_p = float(2 * stats.t.sf(abs(nb_t), df)) if nb_se else float("nan")

    return {
        "mean_delta": m, "se": se, "t": t, "p": p,
        "ci_lo": m - k * se, "ci_hi": m + k * se,
        "nb_se": nb_se, "nb_t": nb_t, "nb_p": nb_p,
        "nb_ci_lo": m - k * nb_se, "nb_ci_hi": m + k * nb_se,
        "n_pairs": len(d), "n_negative": sum(1 for x in d if x < 0),
        "per_fold": d,
    }


def mde(a, b, power=0.80):
    """Minimum detectable paired effect at `power` for this contrast.

    Both quantiles are derived from the actual degrees of freedom. The alpha term was
    fixed earlier; the power term was not, and until 2026-08-11 it was hardcoded at
    1.533, which is t.ppf(0.90, 4). That delivers 88.9% power, not the ~80% the methods
    section claims, and inflates every MDE by about 16% -- in the direction that makes
    the study's nulls look better supported than they are.
    """
    if len(a) != len(b):
        raise ValueError(f"mde() needs matched folds, got {len(a)} and {len(b)}. "
                         f"zip() would have silently truncated to the shorter arm.")
    d = [x - y for x, y in zip(a, b)]
    df = len(d) - 1
    sd = float(np.std(d, ddof=1))
    return (crit(df) + float(stats.t.ppf(power, df))) * sd / math.sqrt(len(d))


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def _run_timestamp(run_dir):
    """Sort key from the trailing _YYYYMMDD_HHMMSS in the run directory name.

    st_mtime is unsafe here: this tree sits under OneDrive, and a re-synced older
    directory can acquire a newer mtime and silently become the source of a
    reported number.
    """
    tail = run_dir.name.rsplit("_", 2)
    if len(tail) == 3:
        try:
            return datetime.strptime(f"{tail[1]}_{tail[2]}", "%Y%m%d_%H%M%S")
        except ValueError:
            pass
    return datetime.fromtimestamp(run_dir.stat().st_mtime)


def discover_new_arms(master):
    """Absorb any complete run under PP_ROOT that master does not already have."""
    if not PP_ROOT.exists():
        return master, []
    added, skipped = [], []
    for armdir in sorted(p for p in PP_ROOT.iterdir() if p.is_dir()):
        if armdir.name in SKIP_DIRS:
            continue
        runs = sorted([r for r in armdir.iterdir()
                       if r.is_dir() and (r / "summary.json").exists()],
                      key=_run_timestamp)
        if not runs:
            continue
        key = ARM_DIR_TO_KEY.get(armdir.name)
        if key is None:
            skipped.append(f"{armdir.name} (not in ARM_DIR_TO_KEY)")
            continue
        if key in master["arms"]:
            continue
        run = runs[-1]
        d = json.loads((run / "summary.json").read_text())
        results = sorted(d["fold_results"], key=lambda r: r["fold_idx"])
        idx = [r["fold_idx"] for r in results]
        # An interrupted run leaves partial checkpoints. Downstream, a short arm
        # would zip-truncate every paired contrast and abort table T5.
        if idx != list(range(N_FOLDS_EXPECTED)):
            skipped.append(f"{armdir.name} (folds {idx}, expected 0-{N_FOLDS_EXPECTED - 1})")
            continue
        cfg = run / "config.yaml"
        master["arms"][key] = {
            "label": armdir.name.replace("_", " "),
            "endpoint": key.rsplit("_", 1)[1],
            "folds": [round(float(r["best_metric"]), 6) for r in results],
            "source": str(run / "summary.json"),
            "run_timestamp": _run_timestamp(run).isoformat(timespec="seconds"),
            "config": str(cfg) if cfg.exists() else None,
            "auto_discovered": True,
        }
        added.append(key)
    for s in skipped:
        print(f"  skipped {s}")
    return master, added


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------
def build_tables(m):
    TABLES.mkdir(parents=True, exist_ok=True)
    arms = m["arms"]
    written = {}

    # T1 - every arm, mean +/- SE and per-fold
    rows = []
    for k, a in arms.items():
        mu, se = mse(a["folds"])
        rows.append({
            "arm": k, "label": a["label"], "endpoint": a["endpoint"],
            "mean_c_index": round(mu, 4), "se": round(se, 4),
            **{f"fold_{i}": round(v, 4) for i, v in enumerate(a["folds"])},
            "n_folds": len(a["folds"]),
        })
    t1 = pd.DataFrame(rows).sort_values(["endpoint", "mean_c_index"], ascending=[True, False])
    written["T1_all_arms"] = t1

    # T2 - pathway source ablation
    src = ["full_OS", "kegg_medicus_OS", "kegg_legacy_OS"]
    g = m["graph_sizes"]
    t2 = pd.DataFrame([{
        "pathway source": arms[k]["label"], "pathways": g[k]["pathways"],
        "genes": g[k]["genes"], "edges": g[k]["edges"],
        "mean_c_index": round(mse(arms[k]["folds"])[0], 4),
        "se": round(mse(arms[k]["folds"])[1], 4),
    } for k in src if k in arms])
    written["T2_pathway_source"] = t2

    # T3 - branch ablation and the shuffled control
    order = ["full_OS", "wsi_only_OS", "shuffled_OS", "gene_only_OS"]
    t3 = pd.DataFrame([{
        "arm": arms[k]["label"],
        "parameters": m["parameters"].get(k, ""),
        "mean_c_index": round(mse(arms[k]["folds"])[0], 4),
        "se": round(mse(arms[k]["folds"])[1], 4),
    } for k in order if k in arms])
    written["T3_branch_ablation"] = t3

    # T4 - paired contrasts, the statistics table
    contrasts = [
        ("kegg_medicus_OS", "full_OS", "KEGG-medicus vs Reactome"),
        ("kegg_legacy_OS", "full_OS", "KEGG-legacy vs Reactome"),
        ("full_OS", "wsi_only_OS", "full vs image-only  (net value of the gene branch)"),
        ("full_OS", "shuffled_OS", "real vs shuffled genes  (signal in the gene branch)"),
        ("shuffled_OS", "wsi_only_OS", "shuffled vs image-only  (cost of carrying the branch)"),
        ("full_DSS", "wsi_only_DSS", "full vs image-only  [disease-specific survival]"),
        ("full_PFI", "wsi_only_PFI", "full vs image-only  [progression-free interval]"),
    ]
    rows = []
    for a, b, label in contrasts:
        if a not in arms or b not in arms:
            rows.append({"contrast": label, "status": "not run yet"})
            continue
        r = paired(arms[a]["folds"], arms[b]["folds"])
        rows.append({
            "contrast": label, "status": "",
            "mean_delta": round(r["mean_delta"], 4), "se": round(r["se"], 4),
            "t": round(r["t"], 2), "p": round(r["p"], 3),
            "ci_95_lo": round(r["ci_lo"], 4), "ci_95_hi": round(r["ci_hi"], 4),
            "n_pairs": r["n_pairs"],
            "folds_favouring_second": r["n_negative"],
            "mde_80pct_power": round(mde(arms[a]["folds"], arms[b]["folds"]), 4),
        })
    written["T4_paired_contrasts"] = pd.DataFrame(rows)

    # T5 - per-fold matrix, this is where fold 3 shows up. Index length is derived
    # rather than pinned at 5: a hardcoded range(5) aborted the entire build with a
    # length mismatch the moment any arm had a different number of folds.
    n_max = max(len(a["folds"]) for a in arms.values())
    fm = {arms[k]["label"]: list(arms[k]["folds"]) + [float("nan")] * (n_max - len(arms[k]["folds"]))
          for k in arms}
    t5 = pd.DataFrame(fm, index=[f"fold_{i}" for i in range(n_max)]).T.round(4)
    t5.insert(0, "mean", t5.mean(axis=1).round(4))
    t5.index.name = "arm"
    written["T5_per_fold"] = t5.reset_index()

    # T6 - fold composition, context for fold 3
    written["T6_fold_composition"] = pd.DataFrame(m["fold_meta"])

    # T7 - parameter budget
    written["T7_parameter_budget"] = pd.DataFrame(m["parameter_budget"])

    for name, df in written.items():
        df.to_csv(TABLES / f"{name}.csv", index=False)

    # The workbook is a convenience copy of the CSVs. It used to raise
    # ModuleNotFoundError when openpyxl was absent -- after the master had already
    # been rewritten and before any figure was drawn, leaving the three outputs
    # out of sync. It can no longer take the build down with it.
    try:
        from openpyxl.styles import Font
        with pd.ExcelWriter(TABLES / "ProtoPathway_results.xlsx", engine="openpyxl") as xl:
            for name, df in written.items():
                df.to_excel(xl, sheet_name=name[:31], index=False)
                ws = xl.sheets[name[:31]]
                for col in ws.columns:
                    width = max(len(str(c.value)) if c.value is not None else 0 for c in col) + 3
                    ws.column_dimensions[col[0].column_letter].width = min(width, 55)
                for c in ws[1]:
                    c.font = Font(bold=True)
    except ImportError:
        print("  openpyxl not installed - CSVs written, workbook skipped")
    return written


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
# Axis labels for figures. The full descriptive labels in results_master.json are
# right for tables but are the widest fixed-point element in every figure -- "full
# model (genes + image), Reactome" alone is 62 mm of y-label column, which is why no
# figsize could bring the output down to the 150 mm text width. Tables keep the long
# form; figures use these and let the caption carry the detail.
SHORT_LABEL = {
    "full_OS": "full model", "kegg_medicus_OS": "KEGG-MEDICUS", "kegg_legacy_OS": "KEGG-legacy",
    "wsi_only_OS": "image only", "gene_only_OS": "genes only", "shuffled_OS": "shuffled genes",
    "published_ckpt_OS": "published ckpt", "full_DSS": "full model", "full_PFI": "full model",
    "wsi_only_DSS": "image only", "wsi_only_PFI": "image only",
}


def slab(arms, k):
    return SHORT_LABEL.get(k, arms[k]["label"])


CAPTIONS = {}


def write_captions():
    """Figure captions for the thesis, in figure order, ready to paste."""
    lines = ["# Figure captions", "",
             "Generated by build_results.py. The PDF in figures/ carries no title -- the",
             "text below is the caption. The PNG keeps its title for slide use.", ""]
    for i, (name, c) in enumerate(sorted(CAPTIONS.items()), start=1):
        lines.append(f"**Figure {i}. {c['title']}**  ")
        lines.append(f"`{name}.pdf`  ")
        for n in c["notes"]:
            lines.append(f"{n}  ")
        lines.append("")
    (FIGURES / "captions.md").write_text("\n".join(lines), encoding="utf8")


def save(fig, name, layout="constrained"):
    """PDF for the thesis (vector, scales without resampling), PNG at 300 dpi for
    slides and for Word, which handles PDF placement poorly. Fonts are embedded as
    TrueType (fonttype 42) rather than Type 3 so the text stays selectable and
    searchable in the submitted document.

    Delivered width is pinned to THESIS_WIDTH_IN so every figure drops into the
    thesis at 100% and the 9 pt labels really are 9 pt on the page. Left to itself,
    bbox_inches='tight' delivered 167-198 mm across the five figures, so the
    document would rescale each by a different factor.

    Width turns out not to be controllable by figsize at all. Measured on F1:
    figsize 5.9 / 4.9 / 3.9 / 3.0 in all produced 174.7-178.3 mm of output. The
    extent is set by text that is fixed in points -- the left-aligned title and the
    y-label column -- so shrinking the figure shrinks the axes toward zero while the
    text stays exactly as wide. No figsize solves it.

    So the title comes out of the figure. In a thesis the caption carries that text
    anyway; a title baked into the image duplicates it and is the single widest
    element here. The PNG keeps its title for slides, the PDF drops it, and the text
    is written to captions.md ready to paste under the figure.
    """
    FIGURES.mkdir(parents=True, exist_ok=True)

    # Slides: title in the image, since a deck has no caption.
    fig.savefig(FIGURES / f"{name}.png", dpi=DPI_RASTER, bbox_inches="tight")

    # Thesis: strip the title and any figure-level note, both of which belong in
    # the caption, then emit the vector PDF.
    # get_title() defaults to loc='center'; every title here is set loc='left',
    # so the default returned an empty string and every caption came out blank.
    title = next((t for ax in fig.axes
                  for t in (ax.get_title(loc="left") or ax.get_title(),) if t), "")
    notes = [t.get_text() for t in fig.texts if t.get_text()]
    for ax in fig.axes:
        ax.set_title("")
    for t in fig.texts:
        t.set_text("")
    fig.savefig(FIGURES / f"{name}.pdf", bbox_inches="tight")
    CAPTIONS[name] = {"title": title, "notes": notes}
    plt.close(fig)


def dotplot(ax, labels, means, ses, colors, xlabel, chance=True):
    y = np.arange(len(labels))[::-1]
    for yi, mu, se, col in zip(y, means, ses, colors):
        ax.plot([mu - se, mu + se], [yi, yi], color=col, lw=2, solid_capstyle="round", alpha=0.55)
        ax.plot(mu, yi, "o", ms=9, color=col, mec="white", mew=1.6, zorder=3)
        ax.annotate(f"{mu:.3f}", (mu, yi), textcoords="offset points", xytext=(0, 12),
                    ha="center", fontsize=9, color=C["body"], fontweight="bold")
    if chance:
        ax.axvline(0.5, color=C["muted"], lw=1, ls=":", zorder=0)
        ax.annotate("chance", (0.5, y[-1] - 0.55), fontsize=8, color=C["muted"], ha="center")
    ax.set_yticks(y)
    ax.set_yticklabels(labels, color=C["body"])
    ax.set_xlabel(xlabel, color=C["body"])
    ax.grid(axis="x", color=C["grid"], lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(left=False)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)


def fig1_main(m):
    arms = m["arms"]
    order = [k for k in ["full_OS", "wsi_only_OS", "shuffled_OS", "gene_only_OS"] if k in arms]
    labels = [slab(arms, k) for k in order]
    means, ses = zip(*[mse(arms[k]["folds"]) for k in order])
    fig, ax = plt.subplots(figsize=(THESIS_WIDTH_IN, 2.6))
    dotplot(ax, labels, means, ses, [ARM_COLOR[k] for k in order],
            "Concordance index (5-fold CV, mean ± SE)")
    ax.set_xlim(0.44, 0.80)
    ax.set_title("Gene branch contribution on TCGA-BLCA overall survival",
                 loc="left", fontweight="bold", pad=16)
    save(fig, "F1_branch_ablation")


def fig2_contrasts(m):
    arms = m["arms"]
    # Parentheticals moved to the caption: as two-line labels they were the widest
    # element in the figure and pushed the output to 199 mm against a 150 mm column.
    specs = [
        ("full_OS", "shuffled_OS", "real − shuffled", C["shuffled"]),
        ("shuffled_OS", "wsi_only_OS", "shuffled − image", C["gene"]),
        ("full_OS", "wsi_only_OS", "full − image", C["full"]),
        ("kegg_medicus_OS", "full_OS", "MEDICUS − Reactome", C["muted"]),
        ("kegg_legacy_OS", "full_OS", "legacy − Reactome", C["muted"]),
    ]
    specs = [s for s in specs if s[0] in arms and s[1] in arms]
    fig, ax = plt.subplots(figsize=(THESIS_WIDTH_IN - 0.7, 2.9))
    y = np.arange(len(specs))[::-1]
    for yi, (a, b, lab, col) in zip(y, specs):
        r = paired(arms[a]["folds"], arms[b]["folds"])
        ax.plot([r["ci_lo"], r["ci_hi"]], [yi, yi], color=col, lw=2, solid_capstyle="round", alpha=0.55)
        ax.plot(r["mean_delta"], yi, "o", ms=9, color=col, mec="white", mew=1.6, zorder=3)
        # The numeric delta and p columns are gone. They sat outside the axes and
        # were ~40 mm of the width on their own, and every value is already in
        # T4_paired_contrasts, which the caption points to. A forest plot's job is
        # to show where the intervals sit relative to zero.
    ax.axvline(0, color=C["ink"], lw=1.2, zorder=0)
    ax.set_yticks(y)
    ax.set_yticklabels([s[2] for s in specs], color=C["body"], fontsize=9)
    ax.set_xlabel("Paired difference in C-index (95% CI, n = 5 folds)", color=C["body"])
    ax.set_xlim(-0.06, 0.06)
    ax.grid(axis="x", color=C["grid"], lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(left=False)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.set_title("Every contrast is paired fold-for-fold on identical patients",
                 loc="left", fontweight="bold", pad=16)
    # Computed, not typed. These two numbers were previously literal characters in
    # the caption and matched the table only by coincidence; any new arm would have
    # left the figure asserting stale values.
    mdes = {lab: mde(arms[a]["folds"], arms[b]["folds"]) for a, b, lab, _ in specs}
    crossing = sum(1 for a, b, _, _ in specs
                   if paired(arms[a]["folds"], arms[b]["folds"])["ci_lo"] <= 0
                   <= paired(arms[a]["folds"], arms[b]["folds"])["ci_hi"])
    note = (f"{crossing} of {len(specs)} intervals cross zero at n = {len(next(iter(arms.values()))['folds'])} folds. "
            f"Minimum detectable effect ranges {min(mdes.values()):.3f} to {max(mdes.values()):.3f}.")
    fig.text(0.01, -0.06, note, fontsize=7.5, color=C["muted"])
    save(fig, "F2_paired_contrasts")


def fig3_per_fold(m):
    arms = m["arms"]
    order = [k for k in ["full_OS", "wsi_only_OS", "shuffled_OS", "gene_only_OS"] if k in arms]
    fig, ax = plt.subplots(figsize=(THESIS_WIDTH_IN - 1.4, 3.0))
    x = np.arange(5)
    for k in order:
        ax.plot(x, arms[k]["folds"], "-o", color=ARM_COLOR[k], ms=6, lw=1.8,
                mec="white", mew=1.2, label=slab(arms, k))
    ax.axhline(0.5, color=C["muted"], lw=1, ls=":", zorder=0)
    ax.annotate("chance", (4.28, 0.5), fontsize=8, color=C["muted"], va="center")
    ax.axvspan(2.6, 3.4, color=C["grid"], alpha=0.55, zorder=0)
    ax.annotate("fold 3", (3, 0.775), fontsize=9, color=C["body"], ha="center", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([f"fold {i}" for i in x])
    ax.set_ylabel("C-index", color=C["body"])
    ax.set_ylim(0.42, 0.80)
    ax.set_xlim(-0.3, 4.45)
    ax.grid(axis="y", color=C["grid"], lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, fontsize=8.5, ncol=4, loc="upper center",
              bbox_to_anchor=(0.5, -0.13), columnspacing=1.2, handletextpad=0.5)
    ax.set_title("Fold 3: every image-based arm collapses, genes-only peaks",
                 loc="left", fontweight="bold", pad=16)
    save(fig, "F3_per_fold")


def fig4_pathway_source(m):
    arms, g = m["arms"], m["graph_sizes"]
    order = [k for k in ["full_OS", "kegg_medicus_OS", "kegg_legacy_OS"] if k in arms]
    labels = [f"{slab(arms, k)}\n{g[k]['pathways']} pathways" for k in order]
    means, ses = zip(*[mse(arms[k]["folds"]) for k in order])
    fig, ax = plt.subplots(figsize=(THESIS_WIDTH_IN, 2.4))
    dotplot(ax, labels, means, ses, [C["full"]] * len(order),
            "Concordance index (5-fold CV, mean ± SE)", chance=False)
    ax.set_xlim(0.55, 0.72)
    ax.set_title("Swapping the pathway database does not move the score",
                 loc="left", fontweight="bold", pad=16)
    save(fig, "F4_pathway_source")


def fig5_endpoints(m):
    arms = m["arms"]
    # Abbreviations, expanded in the caption. The full phrases were the widest fixed
    # element in this figure.
    groups = [("OS", "Overall survival"), ("DSS", "Disease-specific"), ("PFI", "Progression-free")]
    fig, ax = plt.subplots(figsize=(THESIS_WIDTH_IN - 1.4, 3.0))
    y = np.arange(len(groups))[::-1]
    plotted = set()
    for yi, (ep, name) in zip(y, groups):
        # Label above the upper series and below the lower one. With both labels
        # offset upward they collide whenever the two arms land close in x, which
        # they do on overall survival (0.637 vs 0.633).
        for off, base, col, dy in [(0.16, "full", C["full"], 10),
                                   (-0.16, "wsi_only", C["wsi"], -16)]:
            k = f"{base}_{ep}"
            if k not in arms:
                continue
            mu, se = mse(arms[k]["folds"])
            lab = {"full": "full model", "wsi_only": "image only"}[base]
            ax.plot([mu - se, mu + se], [yi + off] * 2, color=col, lw=2, alpha=0.55, solid_capstyle="round")
            ax.plot(mu, yi + off, "o", ms=8, color=col, mec="white", mew=1.5, zorder=3,
                    label=lab if lab not in plotted else None)
            plotted.add(lab)
            ax.annotate(f"{mu:.3f}", (mu, yi + off), textcoords="offset points", xytext=(0, dy),
                        ha="center", fontsize=8, color=C["body"], fontweight="bold")
    missing = [ep for ep, _ in groups if f"wsi_only_{ep}" not in arms]
    ax.set_yticks(y)
    ax.set_yticklabels([f"{n}\n{m['endpoint_events'][ep]} events" for ep, n in groups], color=C["body"], fontsize=9)
    ax.set_xlabel("Concordance index (5-fold CV, mean ± SE)", color=C["body"])
    ax.set_xlim(0.55, 0.72)
    ax.set_ylim(-0.6, len(groups) - 0.35)
    ax.grid(axis="x", color=C["grid"], lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(left=False)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    ax.set_title("Does the gene branch earn more on a cancer-specific endpoint?",
                 loc="left", fontweight="bold", pad=16)
    if missing:
        fig.text(0.01, -0.07, f"Image-only arm still missing for: {', '.join(missing)}. "
                              "Until those finish the endpoint rows cannot answer the title.",
                 fontsize=7.5, color=C["gene"])
    save(fig, "F5_endpoints")


# ---------------------------------------------------------------------------
def main():
    # This script regenerates T1-T7 and F1-F5 from results_master.json, whose arm values were
    # produced at the released learning rate of 1e-5 and are superseded. Those outputs have
    # been moved to _superseded/. The file is kept because build_question_figures.py and
    # build_diagnostic_figures.py import its palette, sizing and caption handling.
    print("build_results.py regenerates SUPERSEDED tables and figures (see README.md).")
    print("Pass --i-know to run anyway.\n")
    import sys
    if "--i-know" not in sys.argv:
        return
    sys.argv = [a for a in sys.argv if a != "--i-know"]
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-discover", action="store_true",
                    help=f"skip scanning {PP_ROOT} for new runs")
    ap.add_argument("--commit", action="store_true",
                    help="write newly discovered arms back into results_master.json. "
                         "Without this the scan is reported but the master is left alone.")
    args = ap.parse_args()

    m = json.loads(MASTER.read_text())
    if not args.no_discover:
        m, added = discover_new_arms(m)
        if added and args.commit:
            backup = MASTER.with_suffix(f".{datetime.now():%Y%m%d_%H%M%S}.bak")
            shutil.copy2(MASTER, backup)
            MASTER.write_text(json.dumps(m, indent=2))
            print(f"absorbed new arms: {', '.join(added)}  (backup: {backup.name})")
        elif added:
            print(f"would absorb: {', '.join(added)}   -- re-run with --commit to write them")
        else:
            print("no new complete runs found under", PP_ROOT)

    # Figures before the workbook: the Excel step is the one that can fail on a
    # missing optional dependency, and it must not leave figures unregenerated.
    fig1_main(m); fig2_contrasts(m); fig3_per_fold(m); fig4_pathway_source(m); fig5_endpoints(m)
    write_captions()
    for f in sorted(FIGURES.glob("*.pdf")):
        print(f"  figure {f.stem}")

    tables = build_tables(m)
    for name, df in tables.items():
        print(f"  table  {name:24s} {df.shape[0]:>3} rows")

    # Any arm in master that no figure plots is invisible in the write-up.
    plotted = set()
    for lst in (["full_OS", "wsi_only_OS", "shuffled_OS", "gene_only_OS"],
                ["full_OS", "kegg_medicus_OS", "kegg_legacy_OS"],
                [f"{b}_{e}" for b in ("full", "wsi_only") for e in ("OS", "DSS", "PFI")]):
        plotted.update(lst)
    unplotted = [k for k in m["arms"] if k not in plotted]
    if unplotted:
        print(f"  NOTE: in master but on no figure: {', '.join(unplotted)}")

    print(f"\nWrote {len(list(TABLES.glob('*')))} files to {TABLES}")
    print(f"Wrote {len(list(FIGURES.glob('*')))} files to {FIGURES}")


if __name__ == "__main__":
    main()
