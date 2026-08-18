"""
Collect results for the three new arms and compare them, paired fold-for-fold, against the
existing OS baseline (results_reactome/eval, 0.6372).

Reads train's summary.json rather than running `evaluate`. That is not a shortcut with a
cost: the splits are pure CV with no held-out test set (splits_*.csv has only train/val
columns), so `evaluate` re-scores the same Val fold the checkpoint was selected on and
reproduces train's best_metric exactly. Verified on the existing runs: train logged
"Fold 0: 0.5379" and eval_gene_only/cv_metrics.json holds 0.53789731. Identical.
Skipping evaluate therefore costs zero information and saves ~5 h per gene-containing arm.

Run:  python collect_next.py
"""
import csv
import json
import math
import statistics as st
from pathlib import Path

TCGA = Path("C:/Users/gonli/OneDrive/Documents/Claude/Projects/Image/Seajanth_Image/new_analysis_2026/tcga")
PP = Path("C:/Users/gonli/pp")
OUT = Path(__file__).resolve().parent / "next_results.csv"

BASELINE = [0.6071719641401793, 0.7566728739913098, 0.666965085049239,
            0.5114942528735632, 0.6435483870967742]  # results_reactome/eval, OS, full model

ARMS = {
    "shuffled_genes": "full model, patient-permuted expression (control)",
    "dss":            "full model, disease-specific survival",
    "pfi":            "full model, progression-free interval",
}


def load(arm):
    root = PP / arm
    if not root.exists():
        return None
    cands = sorted([p for p in root.iterdir() if p.is_dir() and (p / "summary.json").exists()],
                   key=lambda p: p.stat().st_mtime)
    if not cands:
        return None
    d = json.loads((cands[-1] / "summary.json").read_text())
    folds = sorted(d["fold_results"], key=lambda r: r["fold_idx"])
    return [float(r["best_metric"]) for r in folds]


def mse(xs):
    m = st.mean(xs)
    return m, (st.stdev(xs) / math.sqrt(len(xs)) if len(xs) > 1 else 0.0)


def main():
    bm, bse = mse(BASELINE)
    print("\n" + "=" * 78)
    print("TCGA-BLCA | ProtoPathway | new arms vs the OS full-model baseline")
    print("=" * 78)
    print(f"{'arm':<16}{'C-index':<18}{'paired delta vs OS full':<26}{'reading'}")
    print("-" * 78)
    print(f"{'OS full (ref)':<16}{bm:.4f} +/- {bse:.4f}   {'-':<26}")

    rows = [["arm", "mean_c_index", "se", "delta_vs_os_full", "se_delta", "t_df4", "folds", "note"]]
    rows.append(["os_full (ref)", f"{bm:.4f}", f"{bse:.4f}", "", "", "",
                 ";".join(f"{x:.4f}" for x in BASELINE), "existing baseline"])

    for arm, note in ARMS.items():
        xs = load(arm)
        if xs is None:
            print(f"{arm:<16}{'(not run yet)'}")
            continue
        m, se = mse(xs)
        d = [a - b for a, b in zip(xs, BASELINE)]
        dm, dse = mse(d)
        t = dm / dse if dse else float("nan")

        if arm == "shuffled_genes":
            reading = ("gene branch is INERT" if abs(dm) < 0.02
                       else "gene branch carries real signal")
        else:
            reading = ("endpoint does not help" if dm < 0.02
                       else "BETTER endpoint, gene branch may be alive here")

        print(f"{arm:<16}{m:.4f} +/- {se:.4f}   {dm:+.4f} +/- {dse:.4f} (t={t:+.2f}){'':<3}{reading}")
        rows.append([arm, f"{m:.4f}", f"{se:.4f}", f"{dm:+.4f}", f"{dse:.4f}", f"{t:+.3f}",
                     ";".join(f"{x:.4f}" for x in xs), note])

    print("-" * 78)
    print("n=5 folds. Minimum detectable paired effect at 80% power is ~0.075 C-index,")
    print("so read a null here as 'no large effect', not as 'no effect'.")
    print("\nThe shuffled_genes arm is the decisive one: same architecture, same fusion, same")
    print("learning rate as the published full model, with only the gene<->patient link broken.")

    with open(OUT, "w", newline="") as f:
        csv.writer(f).writerows(rows)
    print(f"\nWrote {OUT}")


if __name__ == "__main__":
    main()
