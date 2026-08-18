"""
Branch ablation on TCGA-BLCA: does the gene-pathway branch actually contribute?
Compares the full model against WSI-only and gene-only, all on the same splits/seed.

Reads:
  results_reactome/eval/            cv_metrics.json   (full gene+wsi, already run)
  results_reactome/eval_wsi_only/   cv_metrics.json
  results_reactome/eval_gene_only/  cv_metrics.json
Run:  python compare_ablation.py
"""
import csv, json, math, os
import statistics as st

BASE = r"C:/Users/gonli/OneDrive/Documents/Claude/Projects/Image/Seajanth_Image/new_analysis_2026/tcga"

ARMS = {
    "full (gene+wsi)": "results_reactome/eval",
    "wsi_only":        "results_reactome/eval_wsi_only",
    "gene_only":       "results_reactome/eval_gene_only",
}


def load(rel):
    p = os.path.join(BASE, rel, "cv_metrics.json")
    if not os.path.exists(p):
        return None
    d = json.load(open(p))
    pf = d["per_fold"]
    return [pf[f"fold_{i}"]["c_index"] for i in range(len(pf))]


def mse(xs):
    m = st.mean(xs)
    return m, (st.stdev(xs) / math.sqrt(len(xs)) if len(xs) > 1 else 0.0)


def main():
    data = {k: load(v) for k, v in ARMS.items()}
    print("\n" + "=" * 62)
    print("TCGA-BLCA  |  ProtoPathway  |  branch ablation (Reactome cohort)")
    print("=" * 62)
    print(f"{'arm':<18}{'C-index (mean +/- SE)':<26}{'delta vs full':>14}")
    print("-" * 62)
    ref = data.get("full (gene+wsi)")
    for name, rel in ARMS.items():
        xs = data.get(name)
        if xs is None:
            print(f"{name:<18}{'(not run yet)'}")
            continue
        m, se = mse(xs)
        if ref and name != "full (gene+wsi)":
            dm, dse = mse([a - b for a, b in zip(xs, ref)])
            delta = f"{dm:+.4f}+/-{dse:.4f}"
        else:
            delta = "-"
        print(f"{name:<18}{m:.4f} +/- {se:.4f}{'':<6}{delta:>14}")
    print("-" * 62)
    if data.get("wsi_only") and ref:
        wm, _ = mse(data["wsi_only"])
        fm, _ = mse(ref)
        gap = fm - wm
        print(f"\nRead: WSI-only is {wm:.4f} vs full {fm:.4f} (gap {gap:+.4f}).")
        if gap < 0.01:
            print("=> Gene branch adds ~nothing over WSI alone on BLCA. The pathway-source")
            print("   null is because the gene branch is near-dead weight here, not ontology-robustness.")
        else:
            print("=> Gene branch contributes real signal. The pathway-source null means the")
            print("   model is insensitive to the annotation source, not that genes are irrelevant.")
    # csv
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ablation.csv")
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["arm", "mean_c_index", "se", "folds"])
        for name in ARMS:
            xs = data.get(name)
            if xs:
                m, se = mse(xs)
                w.writerow([name, f"{m:.4f}", f"{se:.4f}", ";".join(f"{x:.4f}" for x in xs)])
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
