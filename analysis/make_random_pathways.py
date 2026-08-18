#!/usr/bin/env python3
"""
Build a random-gene-set "vocabulary" in ProtoPathway's pathways_base schema.

    python make_random_pathways.py --match reactome --seed 1234

WHY
---
The fusion arms need a control whose gene sets carry no biology at all but whose SHAPE
matches a real ontology: same number of sets, same size distribution, same gene universe.
If the fusion model cannot separate Reactome from this, the ontology is not what the model
is responding to.

Sizes are matched to the target vocabulary AFTER intersection with the expression matrix,
because that is the graph the model actually sees. Genes are drawn without replacement
within a set, from the expression matrix's gene list, uniformly -- so unlike a real
ontology, no gene is systematically over-represented across sets.

MUST BE RUN WITH THE TRAINING VENV's PYTHON. The repo's preprocess step unpickles this
file, and a DataFrame pickled by pandas 3.x raises StringDtype errors under 2.x.
"""

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--expr", default=str(HERE / "assets/raw_inputs/TCGA-BLCA/rna_clean.csv"))
    ap.add_argument("--match-csv", default=str(HERE / "assets/pathways_v2/reactome/pathways_base_reactome_g3-200_j100.csv"),
                    help="vocabulary whose set-size distribution to copy")
    ap.add_argument("--out-dir", default=str(HERE / "assets/pathways_v2/random_sets"))
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()

    import ast
    expr_cols = pd.read_csv(args.expr, nrows=0).columns
    universe = [c for c in expr_cols if c and not c.startswith("Unnamed:")]
    uset = set(universe)

    ref = pd.read_csv(args.match_csv)
    sizes = []
    for gs in ref["genes"]:
        genes = ast.literal_eval(gs) if isinstance(gs, str) else gs
        n = len({g for g in genes if g in uset})
        if n >= 2:                      # matches the repo's min_genes_present
            sizes.append(n)

    rng = np.random.default_rng(args.seed)
    rows = []
    for i, n in enumerate(sizes):
        genes = sorted(rng.choice(universe, size=min(n, len(universe)), replace=False).tolist())
        rows.append({"pathway_id": f"RANDOM_SET_{i:05d}", "pathway_name": f"RANDOM_SET_{i:05d}",
                     "genes": genes, "gene_count": len(genes), "source": "random"})
    df = pd.DataFrame(rows)

    print(f"  universe: {len(universe)} genes from the expression matrix")
    print(f"  matched to {Path(args.match_csv).parent.name}: {len(df)} sets, "
          f"sizes min {min(sizes)} median {int(np.median(sizes))} max {max(sizes)}")
    print(f"  genes used at least once: {len(set().union(*df['genes']))}")

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    param = f"random_s{args.seed}_g3-200_j100"
    stats = {"total_pathways": len(df), "total_unique_genes": len(set().union(*df["genes"])),
             "mean_genes_per_pathway": float(df.gene_count.mean()),
             "median_genes_per_pathway": float(df.gene_count.median()), "seed": args.seed}
    with open(out / f"pathways_base_{param}.pkl", "wb") as fh:
        pickle.dump({"pathways_df": df, "statistics": stats,
                     "config": {"source": "random", "seed": args.seed,
                                "matched_to": args.match_csv},
                     "parameter_string": param}, fh)
    df.to_csv(out / f"pathways_base_{param}.csv", index=False)
    json.dump(stats, open(out / f"statistics_{param}.json", "w"), indent=2)
    print(f"  wrote {out / f'pathways_base_{param}.pkl'}")


if __name__ == "__main__":
    main()
