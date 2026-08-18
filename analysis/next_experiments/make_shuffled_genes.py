"""
Build the shuffled-gene control matrix for TCGA-BLCA.

WHY: the full-vs-wsi_only gap (0.004) also removes the cross-attention fusion, and the
gene_only arm may just be badly optimised at the shared learning rate. Neither confound
touches this control. Here the architecture is IDENTICAL to the published full model and
only the gene->patient correspondence is destroyed. If the full model still scores ~0.637
on shuffled expression, the gene branch is provably contributing nothing.

WHAT IT DOES: permutes the patient index of gene_expression.csv with a fixed seed, so every
patient receives another patient's complete expression profile. Per-gene marginal
distributions, matrix shape, patient set and gene set are all unchanged, so the bipartite
graph, the WSI features and the splits still line up. Only the gene<->outcome link is broken.

Run on the Windows box (CPU, a few seconds):
    python make_shuffled_genes.py            # seed 1234 -> gene_expression_shuffled.csv
    python make_shuffled_genes.py --seed 1235  # -> gene_expression_shuffled_1235.csv

One permutation is one draw. A single shuffle can be lucky, so the contrast against the
real matrix should be averaged over several seeds before it is quoted.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

TCGA = Path("C:/Users/gonli/OneDrive/Documents/Claude/Projects/Image/Seajanth_Image/new_analysis_2026/tcga")
SRC = TCGA / "results_reactome/processed/TCGA-BLCA/gene_expression.csv"
PROC = TCGA / "results_reactome/processed/TCGA-BLCA"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()
    SEED = args.seed
    DST = PROC / ("gene_expression_shuffled.csv" if SEED == 1234
                  else f"gene_expression_shuffled_{SEED}.csv")

    if not SRC.exists():
        sys.exit(f"FAIL: source not found: {SRC}")

    df = pd.read_csv(SRC, index_col=0)
    original = df.index.to_numpy().astype(str)
    print(f"read  {SRC.name}: {df.shape[0]} patients x {df.shape[1]} genes")

    rng = np.random.default_rng(SEED)
    permuted = rng.permutation(original)

    fixed_points = int((permuted == original).sum())
    if fixed_points > 3:
        sys.exit(f"FAIL: {fixed_points} patients kept their own profile. Rerun with a different SEED.")

    out = df.copy()
    out.index = permuted
    out.index.name = df.index.name
    out = out.loc[original]  # keep the original row order on disk; content is now someone else's

    # --- checks that this is a valid control, not a corrupted file ---
    assert out.shape == df.shape, "shape changed"
    assert set(out.index) == set(original), "patient set changed"
    assert list(out.columns) == list(df.columns), "gene set or order changed"
    col_delta = float((out.sum(axis=0) - df.sum(axis=0)).abs().max())
    assert col_delta < 1e-6, f"per-gene totals changed by {col_delta}, permutation is wrong"
    # derangement check on the actual values: how many patients still hold their own profile
    unchanged = int((out.values == df.loc[out.index].values).all(axis=1).sum())
    assert unchanged <= 3, f"{unchanged} patients still hold their own expression profile"

    out.to_csv(DST)
    print(f"wrote {DST}")
    print(f"  seed={SEED}  patients now holding someone else's profile: "
          f"{len(original) - unchanged}/{len(original)}")
    print(f"  per-gene column sums identical (max delta {col_delta:.2e}) -> marginals preserved")
    print("\nOK. Train against this with:  input.gene_expression=<path above>")


if __name__ == "__main__":
    main()
