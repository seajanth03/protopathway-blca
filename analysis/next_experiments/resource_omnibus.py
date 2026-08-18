#!/usr/bin/env python3
"""
The blocked omnibus over the model-free pathway panel, and the resource-versus-random family.

    python resource_omnibus.py --out ../../../Results

WHY THIS EXISTS
---------------
Two quantities the manuscript relies on were computed by hand in a review document and by
no script in the project: the sensitivity of the blocked F test to dropping the C1
positional negative control, and the Holm adjustment across the sixteen
resource-versus-random screens. A number quoted in a manuscript that no script reproduces
cannot be re-derived when the underlying table changes, so both are computed here.

WHAT IT SETTLES
---------------
The omnibus F(17,68) = 3.26 is read in the draft as evidence that resources differ from
one another. They are eighteen rows, and one of them is a NEGATIVE CONTROL that was
built to be worse. Removing it is not cherry-picking; it is the difference between
"resource matters" and "the negative control behaves as a negative control". The two
sensitivity fits below separate those readings.

The sixteen-way screen has the same shape of problem in reverse. BioCarta is the maximum
of sixteen paired contrasts against the random control, so its uncorrected p is the
minimum of sixteen and means much less than it appears to.

DESIGN
------
Response is the per-fold validation concordance from T15. Resource and fold are crossed
with exactly one observation per cell, so the model is additive by necessity and the
residual carries the resource-by-fold interaction. Fold is a block, not a factor of
interest: the folds are site-disjoint, so the fold term absorbs institutional composition
and is expected to be large.

Both model-free readouts in T15 are analysed. They disagree about the ordering, and a
conclusion that holds under only one of them is a conclusion about the readout.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

RANDOM_CONTROL = "random_sets"
RAW_CONTROL = "raw_genes"
NEGATIVE_CONTROL = "c1_positional"


def long_form(df, foldcol):
    """T15 stores folds as a semicolon-joined string. Explode to one row per (resource, fold)."""
    rows = []
    for r in df.itertuples(index=False):
        vals = [float(v) for v in str(getattr(r, foldcol)).split(";") if v != ""]
        for k, v in enumerate(vals):
            rows.append({"resource": r.resource, "fold": k, "c": v})
    return pd.DataFrame(rows)


def blocked_anova(long, drop=()):
    """Two-way additive ANOVA, resource + fold block, one observation per cell.

    Written out rather than delegated to a formula interface so that the degrees of
    freedom and the variance shares quoted in the manuscript are visible in the code that
    produces them.
    """
    d = long[~long["resource"].isin(drop)]
    piv = d.pivot(index="resource", columns="fold", values="c")
    if piv.isna().any().any():
        raise ValueError("unbalanced panel: every resource must have every fold")
    Y = piv.to_numpy()
    a, b = Y.shape                      # a resources, b folds
    grand = Y.mean()
    ss_res_factor = b * ((Y.mean(axis=1) - grand) ** 2).sum()
    ss_fold = a * ((Y.mean(axis=0) - grand) ** 2).sum()
    ss_total = ((Y - grand) ** 2).sum()
    ss_err = ss_total - ss_res_factor - ss_fold
    df_r, df_f = a - 1, b - 1
    df_e = df_r * df_f
    ms_r, ms_e = ss_res_factor / df_r, ss_err / df_e
    f = ms_r / ms_e
    return {
        "n_resources": a, "n_folds": b,
        "df_resource": df_r, "df_error": df_e,
        "F_resource": float(f),
        "p_resource": float(stats.f.sf(f, df_r, df_e)),
        "F_fold": float((ss_fold / df_f) / ms_e),
        "p_fold": float(stats.f.sf((ss_fold / df_f) / ms_e, df_f, df_e)),
        "pct_var_resource": float(100 * ss_res_factor / ss_total),
        "pct_var_fold": float(100 * ss_fold / ss_total),
        "pct_var_residual": float(100 * ss_err / ss_total),
    }


def paired(a, b, power=0.80):
    """Paired fold-level contrast. Identical arithmetic to Results/build_results.py.

    These quantities are nominal. The five training sets overlap, so the fold differences
    are not independent replicates (Dietterich 1998; Nadeau and Bengio 2003) and the
    t reference distribution does not hold. They are reported as descriptive summaries.
    """
    d = np.asarray(a, float) - np.asarray(b, float)
    n = len(d)
    df = n - 1
    m = float(d.mean())
    se = float(d.std(ddof=1) / np.sqrt(n))
    t = m / se if se else float("nan")
    k = float(stats.t.ppf(0.975, df))
    return {
        "delta": m, "se": se, "t": t,
        "p": float(2 * stats.t.sf(abs(t), df)) if se else float("nan"),
        "ci_lo": m - k * se, "ci_hi": m + k * se,
        "mde": (k + float(stats.t.ppf(power, df))) * float(d.std(ddof=1)) / np.sqrt(n),
    }


def holm(pvals):
    """Holm-Bonferroni step-down adjusted p-values, order preserved."""
    p = np.asarray(pvals, float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(running, 1.0)
    return adj


def benjamini_hochberg(pvals):
    """BH adjusted p-values, order preserved."""
    p = np.asarray(pvals, float)
    m = len(p)
    order = np.argsort(p)[::-1]
    adj = np.empty(m)
    running = 1.0
    for rank, i in enumerate(order):
        running = min(running, m * p[i] / (m - rank))
        adj[i] = min(running, 1.0)
    return adj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="../../../Results")
    args = ap.parse_args()

    out = Path(args.out).resolve() / "tables"
    t15 = pd.read_csv(out / "T15_pathway_score_panel.csv")

    readouts = [("ridge_cox_pca", "ridge_cox_pca_folds"),
                ("xgb_cox", "xgb_cox_folds")]

    anova_rows, screen_rows = [], []
    for readout, foldcol in readouts:
        long = long_form(t15, foldcol)
        print(f"\n=== {readout}: blocked omnibus over {long['resource'].nunique()} rows ===")
        for label, drop in [("all rows", ()),
                            ("excluding the C1 positional negative control",
                             (NEGATIVE_CONTROL,)),
                            ("excluding C1 positional and Hallmark",
                             (NEGATIVE_CONTROL, "hallmark"))]:
            r = blocked_anova(long, drop)
            print(f"  {label:46} F({r['df_resource']},{r['df_error']}) = "
                  f"{r['F_resource']:.3f}, p = {r['p_resource']:.4g}   "
                  f"[resource {r['pct_var_resource']:.1f}% of variance, "
                  f"fold {r['pct_var_fold']:.1f}%]")
            anova_rows.append({"readout": readout, "rows_included": label,
                               "dropped": ";".join(drop) or "none", **r})

        # Two sixteen-way screens, one per control. They answer different questions and the
        # manuscript quotes Holm values from both, so both are emitted rather than one.
        #   vs random sets -> does the BIOLOGY help, holding grouping and set sizes fixed?
        #   vs raw genes   -> does GROUPING help at all?
        # Adjusting within the wrong family is how BioCarta acquires a Holm p of 0.36 in one
        # place and 1.00 in another; the family is named in every row here.
        piv = long.pivot(index="resource", columns="fold", values="c")
        names = [r for r in piv.index if r not in (RANDOM_CONTROL, RAW_CONTROL)]
        for family, control in [("vs_random_sets", RANDOM_CONTROL),
                                ("vs_raw_genes", RAW_CONTROL)]:
            ctrl = piv.loc[control].to_numpy()
            stats_by = {n: paired(piv.loc[n].to_numpy(), ctrl) for n in names}
            praw = [stats_by[n]["p"] for n in names]
            ph, pbh = holm(praw), benjamini_hochberg(praw)
            print(f"\n  {len(names)} resources {family.replace('_', ' ')} "
                  f"({control} = {ctrl.mean():.4f}):")
            for j in np.argsort(praw):
                n = names[j]
                s = stats_by[n]
                print(f"    {n:16} {s['delta']:+.4f}  p={s['p']:.4f}  "
                      f"Holm={ph[j]:.3f}  BH={pbh[j]:.3f}")
                screen_rows.append({"readout": readout, "family": family,
                                    "control": control, "resource": n,
                                    "delta": round(s["delta"], 4),
                                    "ci_lo": round(s["ci_lo"], 4),
                                    "ci_hi": round(s["ci_hi"], 4),
                                    "p_raw": round(s["p"], 4),
                                    "p_holm": round(float(ph[j]), 4),
                                    "p_bh": round(float(pbh[j]), 4),
                                    "mde": round(s["mde"], 4),
                                    "n_in_family": len(names)})
            n_sig = sum(1 for j in range(len(names)) if ph[j] < 0.05)
            n_above = sum(1 for n in names if piv.loc[n].to_numpy().mean() > ctrl.mean())
            print(f"    -> {n_above}/{len(names)} resource means sit above {control}; "
                  f"{n_sig} survive Holm at 0.05")

        # The control-versus-control contrast: grouping with no biology against no grouping.
        # It is the direct test of the mechanism the draft proposed and it is a null, so it
        # belongs in the table rather than in a sentence.
        s = paired(piv.loc[RANDOM_CONTROL].to_numpy(), piv.loc[RAW_CONTROL].to_numpy())
        print(f"\n  {RANDOM_CONTROL} - {RAW_CONTROL} (grouping without biology): "
              f"{s['delta']:+.4f}  95% CI [{s['ci_lo']:+.4f}, {s['ci_hi']:+.4f}]  "
              f"p={s['p']:.4f}  MDE={s['mde']:.4f}")
        screen_rows.append({"readout": readout, "family": "control_vs_control",
                            "control": RAW_CONTROL, "resource": RANDOM_CONTROL,
                            "delta": round(s["delta"], 4),
                            "ci_lo": round(s["ci_lo"], 4), "ci_hi": round(s["ci_hi"], 4),
                            "p_raw": round(s["p"], 4), "p_holm": "", "p_bh": "",
                            "mde": round(s["mde"], 4), "n_in_family": 1})

    pd.DataFrame(anova_rows).to_csv(out / "T31_resource_omnibus.csv", index=False)
    pd.DataFrame(screen_rows).to_csv(out / "T32_resource_vs_random_screen.csv", index=False)
    print(f"\nwrote {out / 'T31_resource_omnibus.csv'}")
    print(f"wrote {out / 'T32_resource_vs_random_screen.csv'}")
    print("\nReading guide: the omnibus is blocked on fold, and the folds are site-disjoint, "
          "so the\nfold term is substantially a site term. Every p-value here is nominal for "
          "the same\nreason as elsewhere -- the panel's five folds share training patients.")


if __name__ == "__main__":
    main()
