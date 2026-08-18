"""
build_kegg_pathways.py
======================

Drop-in KEGG replacement for ProtoPathway's Reactome+Hallmark pathway base.

ProtoPathway's genomic branch is a bipartite GNN over a gene-pathway graph.
The graph is built in two stages:

    Stage 1  preprocess pathways  ->  pathways_base_<params>.pkl   (source-level)
    Stage 2  preprocess genes     ->  bipartite_graph.pt           (cohort-level)

Stage 2 (preprocessing/preprocess_genes.py) consumes ONLY these columns of
`pathways_df` from the Stage-1 pkl:

    pathway_id, pathway_name, genes (list[str]), gene_count, source

It never touches Reactome's `depth` or `category`. The model
(models/protopath.py) consumes only bipartite_graph.pt and is fully agnostic
to where the pathways came from. Therefore swapping Reactome -> KEGG needs NO
model or graph-code changes: we just emit a pkl with the same schema and
repoint one config field.

This script produces `pathways_base_kegg_g<min>-<max>_j<jacc>.pkl` from a
gene-symbol GMT of KEGG gene sets (recommended: MSigDB c2.cp.kegg_medicus or
c2.cp.kegg_legacy, *.symbols.gmt). The output is schema-compatible with what
preprocess_genes.py expects.

Usage
-----
    # from inside the cloned ProtoPathway repo (so utils/ is importable):
    python build_kegg_pathways.py \
        --gmt /path/to/c2.cp.kegg_medicus.v2024.1.Hs.symbols.gmt \
        --out-dir ./processed/pathways \
        --min-genes 3 --max-genes 200 --jaccard 1.0

Then in configs/preprocessing/preprocess_genes.yaml set:
    input.reactome_base: .../processed/pathways/pathways_base_kegg_g3-200_j100.pkl
and re-run:  preprocess genes -> preprocess splits -> train.

Identifier note
---------------
TCGA rna_clean.csv and the Reactome GMT both use HGNC gene SYMBOLS. Use a
*.symbols.gmt so the gene identifier space matches. clusterProfiler's native
KEGG uses Entrez IDs and would need an extra symbol mapping; MSigDB symbol GMTs
avoid that and keep the comparison clean.
"""

import os
import json
import pickle
import argparse
import logging

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s - %(levelname)s - %(message)s",
                    datefmt="%H:%M:%S")


# -----------------------------------------------------------------------------
# GMT parsing (symbol GMTs: name <TAB> url/desc <TAB> gene1 <TAB> gene2 ...)
# -----------------------------------------------------------------------------
def parse_symbol_gmt(path):
    """Return DataFrame[pathway_id, pathway_name, genes, gene_count].

    For KEGG we set pathway_id == pathway_name == the gene-set name (col 0),
    discard the URL/description (col 1), and take cols 2.. as gene symbols.
    """
    records = []
    with open(path, "r") as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            name = parts[0].strip()
            genes = sorted({g.strip() for g in parts[2:] if g and g.strip()})
            if not genes:
                continue
            records.append({
                "pathway_id": name,
                "pathway_name": name,
                "genes": genes,
                "gene_count": len(genes),
            })
    df = pd.DataFrame(records).drop_duplicates(subset="pathway_id")
    logging.info(f"Parsed {len(df)} KEGG gene sets from {os.path.basename(path)}")
    return df


# -----------------------------------------------------------------------------
# Filters (mirror the Reactome pipeline's size + redundancy steps)
# KEGG has no hierarchy, so depth/category filters do not apply.
# -----------------------------------------------------------------------------
def filter_by_size(df, min_genes, max_genes):
    before = len(df)
    out = df[(df["gene_count"] >= min_genes) & (df["gene_count"] <= max_genes)].copy()
    logging.info(f"Size filter ({min_genes}-{max_genes}): {before} -> {len(out)} pathways")
    return out


def _jaccard(a, b):
    a, b = set(a), set(b)
    u = len(a | b)
    return len(a & b) / u if u else 0.0


def remove_redundant(df, jaccard_threshold):
    """Prefer the repo's implementation for exact parity; fall back to a local
    union-find dedup (no extra deps) if utils.pathways is not importable."""
    try:
        from utils.pathways import remove_redundant_pathways
        logging.info("Using repo utils.pathways.remove_redundant_pathways for parity.")
        out, _report = remove_redundant_pathways(df, jaccard_threshold=jaccard_threshold)
        return out
    except Exception as e:  # standalone fallback (no networkx needed)
        logging.warning(f"Repo dedup unavailable ({e}); using local fallback.")
        sets = {r["pathway_id"]: set(r["genes"]) for _, r in df.iterrows()}
        ids = list(sets)
        parent = {i: i for i in ids}

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(a, b):
            parent[find(a)] = find(b)

        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                if _jaccard(sets[ids[i]], sets[ids[j]]) >= jaccard_threshold:
                    union(ids[i], ids[j])
        comps = {}
        for i in ids:
            comps.setdefault(find(i), []).append(i)
        drop = set()
        for members in comps.values():
            members = sorted(members, key=lambda p: (-len(sets[p]), p))  # keep largest
            drop.update(members[1:])
        out = df[~df["pathway_id"].isin(drop)].copy()
        logging.info(f"Redundancy (j>={jaccard_threshold}): {len(df)} -> {len(out)} "
                     f"({len(drop)} removed)")
        return out


def compute_stats(df):
    from collections import Counter
    all_genes, counts = set(), Counter()
    for genes in df["genes"]:
        s = set(genes)
        all_genes |= s
        counts.update(s)
    return {
        "total_pathways": int(len(df)),
        "total_unique_genes": int(len(all_genes)),
        "mean_genes_per_pathway": float(df["gene_count"].mean()),
        "median_genes_per_pathway": float(df["gene_count"].median()),
        "genes_in_single_pathway": int(sum(1 for c in counts.values() if c == 1)),
        "genes_in_10plus_pathways": int(sum(1 for c in counts.values() if c > 10)),
        "mean_pathways_per_gene": float(np.mean(list(counts.values()))) if counts else 0.0,
    }


def run(args):
    df = parse_symbol_gmt(args.gmt)
    df = filter_by_size(df, args.min_genes, args.max_genes)
    df = remove_redundant(df, args.jaccard)
    df["source"] = "kegg"
    df = df[["pathway_id", "pathway_name", "genes", "gene_count", "source"]].reset_index(drop=True)

    stats = compute_stats(df)
    logging.info("=" * 50)
    for k, v in stats.items():
        logging.info(f"  {k}: {v}")
    logging.info("=" * 50)

    param_str = f"kegg_g{args.min_genes}-{args.max_genes}_j{int(args.jaccard * 100)}"
    os.makedirs(args.out_dir, exist_ok=True)

    pkl_path = os.path.join(args.out_dir, f"pathways_base_{param_str}.pkl")
    payload = {
        "pathways_df": df,
        "statistics": stats,
        "config": {"source": "kegg", "gmt": os.path.abspath(args.gmt),
                   "min_genes": args.min_genes, "max_genes": args.max_genes,
                   "jaccard_threshold": args.jaccard},
        "parameter_string": param_str,
    }
    with open(pkl_path, "wb") as fh:
        pickle.dump(payload, fh)
    df.to_csv(os.path.join(args.out_dir, f"pathways_base_{param_str}.csv"), index=False)
    with open(os.path.join(args.out_dir, f"statistics_{param_str}.json"), "w") as fh:
        json.dump(stats, fh, indent=2)

    logging.info(f"\nWrote {pkl_path}")
    logging.info("Next: set input.reactome_base to this pkl in preprocess_genes.yaml, "
                 "then run `preprocess genes`, `preprocess splits`, `train`.")
    return pkl_path


def main():
    p = argparse.ArgumentParser(description="Build a KEGG pathway base for ProtoPathway.")
    p.add_argument("--gmt", required=True, help="KEGG *.symbols.gmt (MSigDB c2.cp.kegg_*)")
    p.add_argument("--out-dir", default="./processed/pathways")
    p.add_argument("--min-genes", type=int, default=3, help="match Reactome baseline (3)")
    p.add_argument("--max-genes", type=int, default=200, help="match Reactome baseline (200)")
    p.add_argument("--jaccard", type=float, default=1.0,
                   help="redundancy threshold (1.0 = exact dups only, matches baseline)")
    run(p.parse_args())


if __name__ == "__main__":
    main()
