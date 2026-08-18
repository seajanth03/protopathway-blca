"""
Verify that the DSS / PFI label files are actually different endpoints, and that their
folds still match the OS baseline. Run this BEFORE spending GPU hours.

Two failure modes this catches:
  1. The endpoint override silently did not take, so you retrain on OS and think it is DSS.
     Expected event counts among the 359 modelled patients: OS 156, DSS 113, PFI 158.
  2. Fold membership drifted, which would break the paired comparison against the 0.637
     baseline. Patient membership should be byte-identical because all three endpoints use
     the same predefined splits and none of the three has missing values.

Run:  python verify_labels.py
"""
import pickle
import sys
from pathlib import Path

import pandas as pd

TCGA = Path("C:/Users/gonli/OneDrive/Documents/Claude/Projects/Image/Seajanth_Image/new_analysis_2026/tcga")
PROC = TCGA / "results_reactome/processed/TCGA-BLCA"
BASE_LABELS = TCGA / "results/processed/TCGA-BLCA/labels.csv"
BASE_SPLITS = TCGA / "results/processed/TCGA-BLCA/data_splits.pkl"

EXPECTED = {"os": 156, "dss": 113, "pfi": 158}

ARMS = {
    "os": (BASE_LABELS, BASE_SPLITS),
    "dss": (PROC / "endpoints/labels_dss.csv", PROC / "endpoints/data_splits_dss.pkl"),
    "pfi": (PROC / "endpoints/labels_pfi.csv", PROC / "endpoints/data_splits_pfi.pkl"),
}


def fold_membership(path):
    with open(path, "rb") as f:
        s = pickle.load(f)
    cv = s["CV"]
    return {k: (sorted(map(str, v["Train"])), sorted(map(str, v["Val"]))) for k, v in cv.items()}


def main():
    ok = True
    ref_folds = None
    print(f"{'arm':>5}  {'n':>4}  {'events':>6}  {'expected':>8}  {'median_t':>8}  status")
    print("-" * 60)
    for arm, (lab, spl) in ARMS.items():
        if not lab.exists():
            print(f"{arm:>5}  {'-':>4}  {'-':>6}  {EXPECTED[arm]:>8}  {'-':>8}  NOT RUN YET ({lab.name})")
            continue
        df = pd.read_csv(lab)
        n, ev = len(df), int(df["event"].sum())
        med = df["survival_time"].median()
        status = "ok" if ev == EXPECTED[arm] else f"MISMATCH (override did not take?)"
        if ev != EXPECTED[arm]:
            ok = False
        print(f"{arm:>5}  {n:>4}  {ev:>6}  {EXPECTED[arm]:>8}  {med:>8.1f}  {status}")

        if spl.exists():
            folds = fold_membership(spl)
            if ref_folds is None:
                ref_folds = folds
            elif folds != ref_folds:
                bad = [k for k in folds if folds.get(k) != ref_folds.get(k)]
                print(f"       ^ FOLD MEMBERSHIP DIFFERS from the OS baseline in: {bad}")
                print("         The paired comparison against 0.637 is invalid. Do not train.")
                ok = False

    if ref_folds:
        print(f"\nfold membership identical across all present arms: "
              f"{len(ref_folds)} folds, val sizes {[len(v[1]) for v in ref_folds.values()]}")

    # distinctness check: DSS must not be a copy of OS
    if ARMS['dss'][0].exists():
        a = pd.read_csv(BASE_LABELS).set_index('case_id')['event']
        b = pd.read_csv(ARMS['dss'][0]).set_index('case_id')['event']
        common = a.index.intersection(b.index)
        differing = int((a.loc[common] != b.loc[common]).sum())
        print(f"OS vs DSS: {differing} patients have a different event flag "
              f"({'good' if differing > 20 else 'SUSPICIOUS, looks like the same endpoint'})")
        if differing <= 20:
            ok = False

    print("\n" + ("ALL CHECKS PASSED - safe to train." if ok else "CHECKS FAILED - fix before training."))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
