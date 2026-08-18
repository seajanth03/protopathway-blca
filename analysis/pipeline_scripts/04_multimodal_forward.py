#!/usr/bin/env python3
"""
Stage 4: gene encoder + cross-modal fusion (completes the ProtoPathway architecture).

Gene encoder:  maps a donor's bulk RNA-seq onto a Reactome gene-pathway graph and
               produces a pathway embedding per pathway.
Fusion:        the slide's 16 prototype tokens (stage 3) query the pathway embeddings
               via cross-attention, yielding a prototype-pathway attention matrix
               [K, P] -- the interpretable cross-modal output -- and a fused vector.

Runs forward on the donors that have BOTH a slide (prototype tokens) and expression.

Honest scope: GTEx is unlabeled normal tissue, so the encoder/fusion weights are NOT
trained (no prediction objective). This proves the full multimodal pipeline assembles
and runs end to end on real paired data, and outputs real per-donor pathway scores.
Training the weights for a result needs labels (clinical cohort or TCGA).

Inputs : gtex/prototypes/<donor>.npy, gtex/salivary_expression_tpm.csv
Outputs: gtex/fusion/<donor>_attn.npy        [K, P] prototype-pathway attention
         gtex/fusion/pathway_scores.csv      donors x pathways (real, interpretable)
         gtex/fusion/summary.txt

Requires: torch, numpy, pandas. Downloads a Reactome mapping (~free, one time).
Run from new_analysis_2026:
    python scripts\\04_multimodal_forward.py
"""

import csv
import sys
import urllib.request
from pathlib import Path

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import pandas as pd
except ImportError as e:
    sys.exit(f"missing dependency: {e} (pip install torch pandas)")

REACTOME_URL = "https://reactome.org/download/current/Ensembl2Reactome_All_Levels.txt"
PROTO_DIR = Path("gtex/prototypes")
EXPR_CSV = Path("gtex/salivary_expression_tpm.csv")
OUT = Path("gtex/fusion")
H = 128                 # shared fusion dim
MIN_GENES, MAX_GENES = 10, 300


def download_reactome():
    OUT.mkdir(parents=True, exist_ok=True)
    dest = Path("gtex/data/Ensembl2Reactome_All_Levels.txt")
    if dest.exists() and dest.stat().st_size > 1000:
        print("[skip] Reactome mapping already downloaded")
        return dest
    print(f"[download] {REACTOME_URL}")
    import shutil
    req = urllib.request.Request(REACTOME_URL, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=120) as r, open(dest, "wb") as f:
        shutil.copyfileobj(r, f)
    print(f"  ok -> {dest} ({dest.stat().st_size/1e6:.1f} MB)")
    return dest


def build_pathway_graph(reactome_file, expr_gene_ids):
    """Return (gene_order, pathway_names, incidence [G,P] float32)."""
    expr_set = {g.split(".")[0]: g for g in expr_gene_ids}     # Ensembl w/o version -> original
    path_to_genes = {}
    with open(reactome_file, encoding="utf-8") as f:
        for line in f:
            c = line.rstrip("\n").split("\t")
            if len(c) < 6 or c[5] != "Homo sapiens":
                continue
            ens, pname = c[0], c[3]
            if ens in expr_set:
                path_to_genes.setdefault(pname, set()).add(expr_set[ens])
    paths = {p: gs for p, gs in path_to_genes.items() if MIN_GENES <= len(gs) <= MAX_GENES}
    genes = sorted({g for gs in paths.values() for g in gs})
    gi = {g: i for i, g in enumerate(genes)}
    pnames = sorted(paths.keys())
    inc = np.zeros((len(genes), len(pnames)), dtype=np.float32)
    for j, p in enumerate(pnames):
        for g in paths[p]:
            inc[gi[g], j] = 1.0
    print(f"pathway graph: {len(genes)} genes x {len(pnames)} pathways")
    return genes, pnames, inc


class GeneEncoder(nn.Module):
    """Bipartite gene->pathway aggregation + projection to H (ProtoPathway-style, untrained)."""
    def __init__(self, P, H):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(1, H), nn.GELU(), nn.Linear(H, H))

    def forward(self, pathway_score):                 # [P]
        return self.proj(pathway_score[:, None])      # [P, H]


class CrossModalFusion(nn.Module):
    """Prototypes query pathways. Returns attention [K,P] and fused [K,H]."""
    def __init__(self, d_img, H):
        super().__init__()
        self.q = nn.Linear(d_img, H)

    def forward(self, prototypes, pathway_emb):        # [K,d_img], [P,H]
        Q = self.q(prototypes)                         # [K,H]
        attn = torch.softmax(Q @ pathway_emb.t() / (H ** 0.5), dim=1)   # [K,P]
        fused = attn @ pathway_emb                     # [K,H]
        return attn, fused


def main():
    torch.manual_seed(0)
    rfile = download_reactome()

    # expression: rows = genes (Name, Description, then samples)
    print("loading expression ...")
    df = pd.read_csv(EXPR_CSV)
    gene_ids = df["Name"].astype(str).tolist()
    sample_cols = [c for c in df.columns if c not in ("Name", "Description")]
    expr = np.log2(df[sample_cols].to_numpy(dtype=np.float32) + 1.0)    # [G_all, S]
    donor_of = {c: "-".join(c.split("-")[:2]) for c in sample_cols}

    genes, pnames, inc = build_pathway_graph(rfile, gene_ids)
    inc_t = torch.from_numpy(inc)                       # [G, P]
    gpos = {g: i for i, g in enumerate(gene_ids)}
    rows = [gpos[g] for g in genes]
    sub = expr[rows, :]                                 # [G, S] aligned to graph genes
    # z-score each gene across samples so pathway scores are comparable
    mu, sd = sub.mean(1, keepdims=True), sub.std(1, keepdims=True) + 1e-6
    subz = torch.from_numpy((sub - mu) / sd)            # [G, S]
    counts = inc_t.sum(0) + 1e-6                        # genes per pathway

    gene_enc = GeneEncoder(len(pnames), H).eval()
    fusion = CrossModalFusion(d_img=1536, H=H).eval()

    OUT.mkdir(parents=True, exist_ok=True)
    # donors with both a slide and expression
    proto_files = {p.stem: p for p in PROTO_DIR.glob("GTEX-*.npy")}
    sample_for_donor = {}
    for c in sample_cols:
        sample_for_donor.setdefault(donor_of[c], c)

    score_rows, summary = [], []
    for donor, pf in sorted(proto_files.items()):
        if donor not in sample_for_donor:
            continue
        s_idx = sample_cols.index(sample_for_donor[donor])
        pscore = (inc_t.t() @ subz[:, s_idx]) / counts          # [P] mean z per pathway
        with torch.inference_mode():
            pemb = gene_enc(pscore)                              # [P,H]
            protos = torch.from_numpy(np.load(pf))               # [K,1536]
            attn, fused = fusion(protos, pemb)                   # [K,P], [K,H]
        np.save(OUT / f"{donor}_attn.npy", attn.numpy())
        score_rows.append((donor, pscore.numpy()))
        top = np.argsort(pscore.numpy())[::-1][:3]
        summary.append(f"{donor}: K={protos.shape[0]} prototypes x P={len(pnames)} pathways | "
                       f"top pathways: " + "; ".join(pnames[i][:40] for i in top))
        print(f"  {donor}: attn {tuple(attn.shape)} | top pathway: {pnames[top[0]][:50]}")

    # pathway scores table (real signal)
    with open(OUT / "pathway_scores.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["donor"] + pnames)
        for donor, sc in score_rows:
            w.writerow([donor] + [round(float(x), 4) for x in sc])
    (OUT / "summary.txt").write_text("\n".join(summary), encoding="utf-8")

    print(f"\nFull multimodal pipeline ran on {len(score_rows)} paired donors.")
    print(f"Prototype-pathway attention: {OUT.resolve()}\\<donor>_attn.npy")
    print(f"Real pathway scores: {(OUT/'pathway_scores.csv')}")
    print("Architecture complete end to end. Training the weights needs labels.")


if __name__ == "__main__":
    main()
