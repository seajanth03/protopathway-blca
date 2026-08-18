#!/usr/bin/env python3
"""
Stage 3: Prototype-MIL WSI encoder (ProtoPathway's image branch).

Compresses each slide's bag of UNI2-h tile features into K=16 morphological
"prototype" tokens. Mechanism (from ProtoPathway):
  - K learned prototypes, initialised with k-means centroids over the tile features
  - tiles soft-assigned to prototypes by cosine similarity at temperature tau=0.1
  - non-negative gates (softplus) weight the prototypes
  - each prototype token = the gated, assignment-weighted mean of its tiles

Here we run the UNSUPERVISED core: prototypes are initialised from the real data and
slides are encoded. (The full model also fine-tunes prototypes/gates against a task
label; GTEx is unlabeled normal tissue, so we stop at initialisation + encoding, which
is enough to see the compression and interpretability.)

Inputs : per-slide UNI2-h embeddings (gtex/embeddings/*.h5)
Outputs: gtex/prototypes/<slide>.npy        [K, D] prototype tokens per slide
         gtex/prototypes/global_prototypes.npy   [K, D] the shared prototypes
         gtex/prototype_usage.csv            slide x prototype assignment mass

Requires: torch, numpy, h5py
Run from new_analysis_2026:
    python scripts\\03_prototype_encoder.py --emb-dir gtex/embeddings --out gtex/prototypes
"""

import argparse
import csv
import glob
import os
import sys
from pathlib import Path

import numpy as np

try:
    import torch
    import torch.nn.functional as F
    import h5py
except ImportError as e:
    sys.exit(f"missing dependency: {e} (pip install torch h5py)")


def load_embeddings(emb_dir):
    out = {}
    for f in sorted(glob.glob(os.path.join(emb_dir, "*.h5"))):
        with h5py.File(f, "r") as h:
            out[Path(f).stem] = np.asarray(h["features"], dtype=np.float32)
    if not out:
        sys.exit(f"no .h5 files in {emb_dir}")
    return out


def spherical_kmeans(X, K, iters=100, seed=0):
    """k-means on L2-normalised features (cosine). X: [N,D] tensor. Returns [K,D]."""
    g = torch.Generator().manual_seed(seed)
    Xn = F.normalize(X, dim=1)
    C = Xn[torch.randperm(Xn.shape[0], generator=g)[:K]].clone()
    for _ in range(iters):
        a = (Xn @ C.t()).argmax(1)
        newC = torch.stack([Xn[a == k].mean(0) if (a == k).any() else C[k] for k in range(K)])
        newC = F.normalize(newC, dim=1)
        if torch.allclose(newC, C, atol=1e-5):
            C = newC
            break
        C = newC
    return C


class PrototypeMIL(torch.nn.Module):
    def __init__(self, prototypes, tau=0.1):
        super().__init__()
        self.prototypes = torch.nn.Parameter(prototypes.clone())   # [K, D]
        self.gates = torch.nn.Parameter(torch.zeros(prototypes.shape[0]))
        self.tau = tau

    def forward(self, tiles):                  # tiles: [N, D]
        P = F.normalize(self.prototypes, dim=1)
        Xn = F.normalize(tiles, dim=1)
        sim = Xn @ P.t()                       # [N, K] cosine
        A = F.softmax(sim / self.tau, dim=1)   # soft assignment
        gate = F.softplus(self.gates)          # [K] non-negative
        W = A * gate[None, :]                  # [N, K]
        tokens = (W.t() @ tiles) / (W.sum(0)[:, None] + 1e-6)   # [K, D]
        return tokens, A


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb-dir", default="gtex/embeddings")
    ap.add_argument("--out", default="gtex/prototypes")
    ap.add_argument("-K", type=int, default=16)
    ap.add_argument("--tau", type=float, default=0.1)
    ap.add_argument("--sample", type=int, default=40000, help="max tiles for k-means init")
    args = ap.parse_args()

    emb = load_embeddings(args.emb_dir)
    D = next(iter(emb.values())).shape[1]
    print(f"{len(emb)} slides, feature dim {D}")

    # pool tiles for prototype initialisation
    pool = np.concatenate(list(emb.values()), axis=0)
    if pool.shape[0] > args.sample:
        idx = np.random.RandomState(0).choice(pool.shape[0], args.sample, replace=False)
        pool = pool[idx]
    print(f"fitting {args.K} prototypes on {pool.shape[0]} tiles ...")
    protos = spherical_kmeans(torch.from_numpy(pool), args.K)

    model = PrototypeMIL(protos, tau=args.tau).eval()

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    np.save(out / "global_prototypes.npy", protos.numpy())

    usage_rows = []
    for name, feats in emb.items():
        with torch.inference_mode():
            tokens, A = model(torch.from_numpy(feats))
        np.save(out / f"{name}.npy", tokens.numpy())
        mass = A.sum(0).numpy(); mass = mass / mass.sum()      # fraction per prototype
        usage_rows.append([name] + [round(float(x), 4) for x in mass])
        top = np.argsort(mass)[::-1][:3]
        print(f"  {name}: {feats.shape[0]} tiles -> {tokens.shape[0]} prototypes | "
              f"top prototypes {list(top)} ({mass[top].round(2)})")

    with open(Path("gtex/prototype_usage.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["slide"] + [f"proto_{k}" for k in range(args.K)])
        w.writerows(usage_rows)

    print(f"\nSaved {len(emb)} x [{args.K}, {D}] prototype token sets to {out.resolve()}")
    print("Each slide is now 16 morphological tokens. Usage matrix: gtex/prototype_usage.csv")


if __name__ == "__main__":
    main()
