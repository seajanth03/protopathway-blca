"""
Wave-2 collector. Answers the two questions wave 1 left open:

  A. Does the gene branch earn more on a cleaner endpoint?
     Needs full vs wsi_only WITHIN each endpoint. Wave 1 only ran the full model on DSS/PFI,
     so that contrast did not exist. run_next2.ps1 supplies the missing wsi_only arms.

  B. Is the -0.0125 shuffle effect real or one lucky permutation?
     Pools the paired per-fold deltas across every shuffle seed, so n goes from 5 to 5 x nseeds.

Reads train's summary.json (see collect_next.py for why `evaluate` is skipped).
Run:  python collect_next2.py
"""
import csv
import json
import math
import statistics as st
from pathlib import Path

PP = Path("C:/Users/gonli/pp")
OUT = Path(__file__).resolve().parent / "next2_results.csv"

# Wave-1 numbers, per fold, all on the shared splits.
KNOWN = {
    "full_os":      [0.6072, 0.7567, 0.6670, 0.5115, 0.6435],
    "wsi_only_os":  [0.6202, 0.6927, 0.6446, 0.5402, 0.6669],
    "full_dss":     [0.6731, 0.6354, 0.6824, 0.5099, 0.7137],
    "full_pfi":     [0.6753, 0.6374, 0.6466, 0.5580, 0.5792],
    "shuffled_1234": [0.6104, 0.7219, 0.6679, 0.5014, 0.6218],
}
SHUFFLE_SEEDS = [1235, 1236, 1237, 1238]


def load(dirname):
    root = PP / dirname
    if not root.exists():
        return None
    cands = sorted([p for p in root.iterdir() if p.is_dir() and (p / "summary.json").exists()],
                   key=lambda p: p.stat().st_mtime)
    if not cands:
        return None
    d = json.loads((cands[-1] / "summary.json").read_text())
    return [float(r["best_metric"]) for r in sorted(d["fold_results"], key=lambda r: r["fold_idx"])]


def sm(xs):
    return st.mean(xs), (st.stdev(xs) / math.sqrt(len(xs)) if len(xs) > 1 else 0.0)


def report(deltas, label, rows, note=""):
    """deltas: flat list of paired per-fold differences."""
    m, se = sm(deltas)
    t = m / se if se else float("nan")
    crit = {4: 2.776, 9: 2.262, 14: 2.145, 19: 2.093, 24: 2.064}.get(len(deltas) - 1, 1.96)
    lo, hi = m - crit * se, m + crit * se
    neg = sum(1 for x in deltas if x < 0)
    print(f"{label:<34}{m:+.4f}  SE {se:.4f}  t={t:+.2f}  "
          f"95%CI[{lo:+.4f},{hi:+.4f}]  n={len(deltas):>2}  {neg}/{len(deltas)} negative")
    rows.append([label, f"{m:+.4f}", f"{se:.4f}", f"{t:+.3f}", f"{lo:+.4f}", f"{hi:+.4f}",
                 len(deltas), f"{neg}/{len(deltas)}", note])


def main():
    rows = [["contrast", "mean_delta", "se", "t", "ci_lo", "ci_hi", "n_paired", "n_negative", "note"]]

    print("\n" + "=" * 96)
    print("A. Does the gene branch earn its place on a cleaner endpoint?")
    print("   (full minus wsi_only, computed WITHIN each endpoint so the labels match)")
    print("=" * 96)
    for ep in ["os", "dss", "pfi"]:
        full = KNOWN.get(f"full_{ep}")
        wsi = KNOWN.get(f"wsi_only_{ep}") or load(f"wsi_only_{ep}")
        if wsi is None:
            print(f"{'full - wsi_only  [' + ep + ']':<34}(wsi_only_{ep} not run yet)")
            continue
        fm, _ = sm(full)
        wm, _ = sm(wsi)
        report([a - b for a, b in zip(full, wsi)], f"full - wsi_only  [{ep}]", rows,
               note=f"full {fm:.4f} vs wsi_only {wm:.4f}")
    print("\n   Reading: if the OS gap (+0.004) grows materially on DSS, the gene branch is")
    print("   being penalised by non-cancer deaths and the endpoint was the problem, not the")
    print("   branch. If it stays flat, the branch adds little regardless of endpoint.")

    print("\n" + "=" * 96)
    print("B. Is the shuffle effect real, or one lucky permutation?")
    print("   (real-gene full model minus shuffled full model, pooled over permutation seeds)")
    print("=" * 96)
    full = KNOWN["full_os"]
    pooled, used = [], []
    for seed in [1234] + SHUFFLE_SEEDS:
        sh = KNOWN.get(f"shuffled_{seed}") or load(f"shuffled_genes_{seed}")
        if sh is None:
            continue
        d = [a - b for a, b in zip(full, sh)]
        m, _ = sm(sh)
        print(f"   seed {seed}: shuffled mean {m:.4f}   per-fold delta vs real "
              f"{[f'{x:+.3f}' for x in d]}")
        pooled += d
        used.append(seed)
    if pooled:
        print()
        report(pooled, f"full(real) - full(shuffled)", rows,
               note=f"pooled over seeds {used}")
        wsi = KNOWN["wsi_only_os"]
        allsh = [KNOWN.get(f"shuffled_{s}") or load(f"shuffled_genes_{s}") for s in [1234] + SHUFFLE_SEEDS]
        allsh = [x for x in allsh if x]
        flat_vs_wsi = [s[i] - wsi[i] for s in allsh for i in range(5)]
        report(flat_vs_wsi, "full(shuffled) - wsi_only", rows,
               note="negative => random gene input is worse than no gene input")
        print("\n   Decomposition (wave-1 point estimates):")
        print("     value of the real gene signal      full(real) - full(shuffled)  = +0.0125")
        print("     cost of carrying the branch        full(shuffled) - wsi_only    = -0.0082")
        print("     net benefit of including it        full(real) - wsi_only        = +0.0043")
        print("   Wave 2 replaces the first line with a pooled estimate over several permutations.")

    with open(OUT, "w", newline="") as f:
        csv.writer(f).writerows(rows)
    print(f"\nWrote {OUT}")


if __name__ == "__main__":
    main()
