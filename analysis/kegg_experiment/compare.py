"""
Compare Reactome vs KEGG-medicus vs KEGG-legacy on TCGA-BLCA.

Reads each arm's newest evaluation/cv_metrics.json (per-fold C-index) and its
processed/TCGA-BLCA/preprocessing_info.json (graph size), prints a comparison
table, and writes comparison.csv next to this script.

Folds are matched across arms (same data_splits.pkl), so the KEGG-vs-Reactome
deltas are PAIRED. With only 5 folds the paired t is indicative, not decisive;
the per-fold deltas and their consistency of sign matter more than the p-value.

Run:  python compare.py
"""
import csv
import glob
import json
import math
import os
import statistics as st

BASE = r"C:/Users/gonli/OneDrive/Documents/Claude/Projects/Image/Seajanth_Image/new_analysis_2026/tcga"

ARMS = {
    "reactome":     "results_reactome",
    "kegg_medicus": "results_kegg_medicus",
    "kegg_legacy":  "results_kegg_legacy2",
}
T_CRIT_DF4 = 2.776  # two-sided 95% critical value for df = n_folds - 1 = 4


def newest_cv_metrics(arm_root):
    # run_all.ps1 copies each arm's cv_metrics.json into <arm>/eval/
    p = os.path.join(arm_root, "eval", "cv_metrics.json")
    if os.path.exists(p):
        return p
    # fallback: an in-place experiments/ layout, if present
    hits = glob.glob(os.path.join(arm_root, "experiments", "TCGA-BLCA", "*",
                                  "evaluation", "cv_metrics.json"))
    return max(hits, key=os.path.getmtime) if hits else None


def load_folds(cv_path):
    with open(cv_path) as f:
        d = json.load(f)
    pf = d["per_fold"]
    return [pf[f"fold_{i}"]["c_index"] for i in range(len(pf))]


def load_graph(arm_root):
    p = os.path.join(arm_root, "processed", "TCGA-BLCA", "preprocessing_info.json")
    if not os.path.exists(p):
        return {}
    with open(p) as f:
        d = json.load(f)
    gs = d.get("graph_statistics", {})
    return {"pathways": d.get("final_pathways"), "genes": d.get("final_genes"),
            "edges": gs.get("num_edges")}


def mean_se(xs):
    m = st.mean(xs)
    se = st.stdev(xs) / math.sqrt(len(xs)) if len(xs) > 1 else 0.0
    return m, se


def main():
    data = {}
    for name, folder in ARMS.items():
        root = os.path.join(BASE, folder)
        cv = newest_cv_metrics(root)
        if cv is None:
            print(f"[skip] {name}: no cv_metrics.json under {folder}/experiments (not trained/evaluated yet)")
            continue
        folds = load_folds(cv)
        data[name] = {"folds": folds, "graph": load_graph(root), "cv_path": cv}

    if "reactome" not in data:
        print("\nReactome baseline missing; train and evaluate it before comparing.")
        return

    print("\n" + "=" * 74)
    print("TCGA-BLCA  |  ProtoPathway  |  pathway-source ablation")
    print("=" * 74)
    hdr = f"{'arm':<14}{'C-index (mean +/- SE)':<26}{'pathways':>9}{'genes':>8}{'edges':>8}"
    print(hdr)
    print("-" * 74)
    for name in ["reactome", "kegg_medicus", "kegg_legacy"]:
        if name not in data:
            continue
        m, se = mean_se(data[name]["folds"])
        g = data[name]["graph"]
        print(f"{name:<14}{m:.4f} +/- {se:.4f}{'':<8}"
              f"{str(g.get('pathways','?')):>9}{str(g.get('genes','?')):>8}{str(g.get('edges','?')):>8}")

    ref = data["reactome"]["folds"]
    print("\nPaired per-fold deltas vs Reactome (positive = KEGG better):")
    print("-" * 74)
    rows = []
    for name in ["kegg_medicus", "kegg_legacy"]:
        if name not in data:
            continue
        arm = data[name]["folds"]
        deltas = [a - r for a, r in zip(arm, ref)]
        md, sed = mean_se(deltas)
        t = md / sed if sed > 0 else float("nan")
        verdict = "n.s."
        if not math.isnan(t):
            verdict = "significant at 0.05" if abs(t) > T_CRIT_DF4 else "not significant (n=5)"
        per = ", ".join(f"{d:+.3f}" for d in deltas)
        print(f"{name:<14} folds [{per}]")
        print(f"{'':<14} mean delta {md:+.4f} +/- {sed:.4f}   t(4)={t:+.2f}   {verdict}")
        rows.append({"arm": name, "mean_delta": md, "se_delta": sed, "t_df4": t,
                     "verdict": verdict, "per_fold_delta": per})

    print("\nReminder: n=5 folds. Read the sign-consistency of the per-fold deltas,")
    print("not just the t. A clean null (KEGG ~ Reactome) is a publishable finding.\n")

    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "comparison.csv")
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["arm", "mean_c_index", "se_c_index", "folds", "pathways", "genes", "edges"])
        for name in ["reactome", "kegg_medicus", "kegg_legacy"]:
            if name not in data:
                continue
            m, se = mean_se(data[name]["folds"])
            g = data[name]["graph"]
            w.writerow([name, f"{m:.4f}", f"{se:.4f}",
                        ";".join(f"{x:.4f}" for x in data[name]["folds"]),
                        g.get("pathways"), g.get("genes"), g.get("edges")])
        w.writerow([])
        w.writerow(["delta_arm", "mean_delta", "se_delta", "t_df4", "verdict", "per_fold_delta"])
        for r in rows:
            w.writerow([r["arm"], f"{r['mean_delta']:.4f}", f"{r['se_delta']:.4f}",
                        f"{r['t_df4']:.3f}", r["verdict"], r["per_fold_delta"]])
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
