"""
build_pathways.py
=================

Generalisation of build_kegg_pathways.py to ANY MSigDB symbol GMT, so that every
pathway resource in the comparison is built through one identical code path.

Why this exists
---------------
build_kegg_pathways.py hardcodes source="kegg" and the output name. That was fine
for a single swap. For a resource comparison it is a liability: the published
reference vocabulary (Reactome depth<=5 + category exclusions + Hallmark supplement)
was NOT built by that path, so "Reactome vs KEGG" was partly a comparison of two
different construction pipelines. Here every resource -- Hallmark, Reactome, GO-BP,
C6, KEGG -- goes GMT -> size filter -> Jaccard dedup -> pkl with the same code and
the same parameters, so the only thing that differs between arms is the ontology.

The published reference arm is kept separately as the anchor to the paper. It is
not one of the compared resources.

Two additions over the KEGG script, both required for an honest reading of the comparison:

1. COVERAGE against the cohort expression matrix. TCGA-BLCA rna_clean.csv carries
   4,999 genes and that universe is itself the Reactome+Hallmark gene space, so a
   resource is penalised for naming genes the matrix never had. Every build now
   reports how much of its own gene space survives intersection, which is the
   number a reader needs in order to tell an ontology effect from a coverage effect.

2. REDUNDANCY after intersection. Size and Jaccard filtering run on the raw GMT,
   before genes are dropped. Two sets that differ only in genes absent from the
   matrix collapse to duplicates the model then sees as separate pathway nodes.
   GO-BP is deeply nested and is expected to be the worst offender here.

Usage
-----
    # whole GMT
    python build_pathways.py --gmt h.all.v2026.1.Hs.symbols.gmt --source hallmark

    # one subcollection out of a combined GMT
    python build_pathways.py --gmt c2.all.v2026.1.Hs.symbols.gmt \
        --source reactome --prefix REACTOME_

    # with coverage reporting (recommended, always)
    python build_pathways.py --gmt c5.go.bp.v2026.1.Hs.symbols.gmt --source gobp \
        --expression assets/raw_inputs/TCGA-BLCA/rna_clean.csv

Output matches what preprocessing/preprocess_genes.py consumes:
    pathways_base_<source>_g<min>-<max>_j<jacc>.pkl
with columns pathway_id, pathway_name, genes, gene_count, source.
"""

import argparse
import hashlib
import json
import logging
import os
import pickle
from collections import Counter

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s - %(levelname)s - %(message)s",
                    datefmt="%H:%M:%S")


# -----------------------------------------------------------------------------
# Provenance. The runbook downloaded GMTs with a v* wildcard and nothing recorded
# what was actually consumed; a resource comparison cannot afford that.
# -----------------------------------------------------------------------------
def file_provenance(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return {
        "path": os.path.abspath(path),
        "sha256": h.hexdigest(),
        "bytes": os.path.getsize(path),
        "mtime": os.path.getmtime(path),
    }


# -----------------------------------------------------------------------------
# GMT parsing. Symbol GMT: name <TAB> url/desc <TAB> gene1 <TAB> gene2 ...
# -----------------------------------------------------------------------------
def parse_symbol_gmt(path, prefix=None):
    records = []
    skipped = 0
    with open(path, "r", encoding="utf8") as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            name = parts[0].strip()
            if prefix and not name.startswith(prefix):
                skipped += 1
                continue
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
    msg = f"Parsed {len(df)} gene sets from {os.path.basename(path)}"
    if prefix:
        msg += f" (prefix {prefix!r}, {skipped} sets from other subcollections skipped)"
    logging.info(msg)
    return df


# -----------------------------------------------------------------------------
# Filters. Identical parameters for every resource; that is the whole point.
# Hierarchy/category filters are not applied to any resource, including Reactome,
# so the arms differ only in ontology content.
# -----------------------------------------------------------------------------
def filter_by_size(df, min_genes, max_genes):
    before = len(df)
    keep = (df["gene_count"] >= min_genes) & (df["gene_count"] <= max_genes)
    dropped = df.loc[~keep, ["pathway_id", "gene_count"]]
    out = df[keep].copy()
    logging.info(f"Size filter ({min_genes}-{max_genes}): {before} -> {len(out)} pathways")
    if len(dropped):
        big = dropped.nlargest(min(10, len(dropped)), "gene_count")
        logging.info("  largest sets dropped: "
                     + ", ".join(f"{r.pathway_id}({r.gene_count})" for r in big.itertuples()))
    return out, dropped.to_dict("records")


def _jaccard(a, b):
    u = len(a | b)
    return len(a & b) / u if u else 0.0


def remove_redundant(df, jaccard_threshold):
    """Prefer the repo implementation for parity; fall back to local union-find."""
    try:
        from utils.pathways import remove_redundant_pathways
        logging.info("Using repo utils.pathways.remove_redundant_pathways for parity.")
        out, _ = remove_redundant_pathways(df, jaccard_threshold=jaccard_threshold)
        return out
    except Exception as e:
        logging.warning(f"Repo dedup unavailable ({e}); using local fallback.")
        sets = {r["pathway_id"]: set(r["genes"]) for _, r in df.iterrows()}
        ids = list(sets)

        # j >= 1.0 means exact duplicates only, which is a hash-group, not a
        # pairwise scan. The baseline uses 1.0, and GO-BP is ~7k sets where the
        # quadratic path would take hours for the same answer.
        if jaccard_threshold >= 1.0:
            groups = {}
            for pid in ids:
                groups.setdefault(frozenset(sets[pid]), []).append(pid)
            drop = set()
            for members in groups.values():
                if len(members) > 1:
                    drop.update(sorted(members)[1:])
            out = df[~df["pathway_id"].isin(drop)].copy()
            logging.info(f"Redundancy (exact duplicates): {len(df)} -> {len(out)} "
                         f"({len(drop)} removed)")
            return out

        parent = {i: i for i in ids}

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        # Below 1.0 a pairwise check is needed, but only sets sharing a gene can
        # reach the threshold. Anchor each comparison on the rarest gene of the
        # smaller set so each candidate pair is generated once.
        by_gene = {}
        for pid, s in sets.items():
            for g in s:
                by_gene.setdefault(g, []).append(pid)
        seen = set()
        for pids in sorted(by_gene.values(), key=len):
            for i in range(len(pids)):
                for j in range(i + 1, len(pids)):
                    key = (pids[i], pids[j]) if pids[i] < pids[j] else (pids[j], pids[i])
                    if key in seen:
                        continue
                    seen.add(key)
                    if _jaccard(sets[key[0]], sets[key[1]]) >= jaccard_threshold:
                        parent[find(key[0])] = find(key[1])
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


# -----------------------------------------------------------------------------
# Coverage + post-intersection redundancy. This is what makes the resource
# comparison readable rather than just runnable.
# -----------------------------------------------------------------------------
def coverage_report(df, expression_csv):
    cols = list(pd.read_csv(expression_csv, nrows=0).columns)
    # rna_clean.csv carries an unnamed index column of patient barcodes; counting
    # it as a gene would inflate the universe to 5,000 and deflate every coverage
    # percentage against it.
    universe = {c for c in cols
                if c and not c.startswith("Unnamed:")
                and c.lower() not in {"case_id", "patient_id", "sample_id", "index", "barcode"}}
    vocab_genes = set().union(*df["genes"]) if len(df) else set()
    present = vocab_genes & universe

    kept, empty = [], 0
    for _, r in df.iterrows():
        g = sorted(set(r["genes"]) & universe)
        if g:
            kept.append({"pathway_id": r["pathway_id"], "n_after": len(g), "genes_after": g})
        else:
            empty += 1

    # duplicates and nesting AFTER intersection -- sets that differ only in genes
    # the matrix never had become indistinguishable nodes in the bipartite graph
    sig = Counter(frozenset(k["genes_after"]) for k in kept)
    identical = sum(c - 1 for c in sig.values() if c > 1)

    by_gene = {}
    for i, k in enumerate(kept):
        for g in k["genes_after"]:
            by_gene.setdefault(g, []).append(i)

    # A strict superset of S contains every gene of S, so anchoring on S's rarest
    # gene finds all of them while touching a fraction of the pairs. Counts each
    # nested pair once, from the contained side.
    as_sets = [set(k["genes_after"]) for k in kept]
    nested = 0
    for i, s in enumerate(as_sets):
        anchor = min(s, key=lambda g: len(by_gene[g]))
        for j in by_gene[anchor]:
            if j != i and len(as_sets[j]) > len(s) and s < as_sets[j]:
                nested += 1

    return {
        "expression_universe_genes": len(universe),
        "vocabulary_genes_raw": len(vocab_genes),
        "vocabulary_genes_in_universe": len(present),
        "vocabulary_gene_coverage_pct": round(100.0 * len(present) / max(1, len(vocab_genes)), 2),
        "universe_exposed_to_model_pct": round(100.0 * len(present) / max(1, len(universe)), 2),
        "pathways_before_intersection": len(df),
        "pathways_with_no_gene_in_universe": empty,
        "pathways_after_intersection": len(kept),
        "identical_pairs_after_intersection": identical,
        "nested_pairs_after_intersection": nested,
        "median_genes_per_pathway_after": float(np.median([k["n_after"] for k in kept])) if kept else 0.0,
    }


def compute_stats(df):
    all_genes, counts = set(), Counter()
    for genes in df["genes"]:
        s = set(genes)
        all_genes |= s
        counts.update(s)
    return {
        "total_pathways": int(len(df)),
        "total_unique_genes": int(len(all_genes)),
        "mean_genes_per_pathway": float(df["gene_count"].mean()) if len(df) else 0.0,
        "median_genes_per_pathway": float(df["gene_count"].median()) if len(df) else 0.0,
        "genes_in_single_pathway": int(sum(1 for c in counts.values() if c == 1)),
        "genes_in_10plus_pathways": int(sum(1 for c in counts.values() if c > 10)),
        "mean_pathways_per_gene": float(np.mean(list(counts.values()))) if counts else 0.0,
    }


def run(args):
    df = parse_symbol_gmt(args.gmt, args.prefix)
    if not len(df):
        raise SystemExit(f"No gene sets parsed from {args.gmt}"
                         + (f" with prefix {args.prefix!r}" if args.prefix else ""))
    df, size_dropped = filter_by_size(df, args.min_genes, args.max_genes)
    df = remove_redundant(df, args.jaccard)
    df["source"] = args.source
    df = df[["pathway_id", "pathway_name", "genes", "gene_count", "source"]].reset_index(drop=True)

    stats = compute_stats(df)
    cov = coverage_report(df, args.expression) if args.expression else None

    logging.info("=" * 62)
    for k, v in stats.items():
        logging.info(f"  {k}: {v}")
    if cov:
        logging.info("  --- coverage against the cohort expression matrix ---")
        for k, v in cov.items():
            logging.info(f"  {k}: {v}")
    logging.info("=" * 62)

    param_str = f"{args.source}_g{args.min_genes}-{args.max_genes}_j{int(args.jaccard * 100)}"
    out_dir = os.path.join(args.out_dir, args.source)
    os.makedirs(out_dir, exist_ok=True)

    pkl_path = os.path.join(out_dir, f"pathways_base_{param_str}.pkl")
    payload = {
        "pathways_df": df,
        "statistics": stats,
        "coverage": cov,
        "config": {
            "source": args.source,
            "gmt": file_provenance(args.gmt),
            "prefix": args.prefix,
            "min_genes": args.min_genes,
            "max_genes": args.max_genes,
            "jaccard_threshold": args.jaccard,
            "expression": file_provenance(args.expression) if args.expression else None,
        },
        "size_filter_dropped": size_dropped,
        "parameter_string": param_str,
    }
    with open(pkl_path, "wb") as fh:
        pickle.dump(payload, fh)
    df.to_csv(os.path.join(out_dir, f"pathways_base_{param_str}.csv"), index=False)
    with open(os.path.join(out_dir, f"statistics_{param_str}.json"), "w") as fh:
        json.dump({"statistics": stats, "coverage": cov, "config": payload["config"]},
                  fh, indent=2, default=str)

    logging.info(f"Wrote {pkl_path}")
    return pkl_path, stats, cov


def main():
    p = argparse.ArgumentParser(description="Build a ProtoPathway pathway base from any MSigDB symbol GMT.")
    p.add_argument("--gmt", required=True, help="MSigDB *.symbols.gmt")
    p.add_argument("--source", required=True,
                   help="short label, e.g. hallmark reactome gobp c6 kegg_medicus")
    p.add_argument("--prefix", default=None,
                   help="keep only sets whose name starts with this, for combined GMTs "
                        "(e.g. REACTOME_ or WP_ inside c2.all)")
    p.add_argument("--expression", default=None,
                   help="cohort expression csv; enables the coverage report")
    p.add_argument("--out-dir", default="./assets/pathways")
    p.add_argument("--min-genes", type=int, default=3)
    p.add_argument("--max-genes", type=int, default=200)
    p.add_argument("--jaccard", type=float, default=1.0)
    run(p.parse_args())


if __name__ == "__main__":
    main()
