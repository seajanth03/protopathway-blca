#!/usr/bin/env python3
"""
Random-patch prototypes: the image-side analogue of the random-gene-set control.

    python make_random_centroids.py --out-dir <processed_dir>/centroids/K16 --seed 1234

WHY THIS AND NOT use_precomputed_centroids=false
------------------------------------------------
Setting that flag makes the encoder initialise its bank with torch.randn, which is not
scale-matched to UNI2-h features. If such an arm underperformed, the cause could be the
scale mismatch rather than the absence of k-means structure, and the control would prove
nothing. The gene-side control worked because random gene sets are REAL genes grouped at
random -- same objects, no biology. The image-side equivalent is REAL patches chosen at
random: same vectors, same scale, no clustering structure.

If prototypes seeded from random patches match k-means prototypes, then the k-means step --
ProtoPathway's stated mechanism for finding morphologically coherent tissue archetypes -- is
not what produces the gain, exactly as curated pathways turned out not to be what produced
the gain on the gene side.

Centroids are drawn from TRAINING patients only, per fold, mirroring how the k-means
centroids are computed in experiments/train.py. Drawing from all patients would leak
validation morphology into the initialisation.

Writes centroids_fold_{i}.pt in the same location and format the trainer expects, so the
run needs no code change -- only paths.processed_dir pointed at the directory holding these.
"""

import argparse
import pickle
from pathlib import Path

import numpy as np
import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wsi", default="C:/Users/gonli/pp/wsi_features_per_patient")
    ap.add_argument("--splits", required=True, help="data_splits.pkl defining the folds")
    ap.add_argument("--out-dir", required=True, help="<processed_dir>/centroids/K16")
    ap.add_argument("--k", type=int, default=16)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--patients-per-fold", type=int, default=16,
                    help="patients to sample patches from; one patch each by default")
    args = ap.parse_args()

    cv = pickle.load(open(args.splits, "rb"))["CV"]
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    wsi = Path(args.wsi)
    rng = np.random.default_rng(args.seed)

    for fname in sorted(cv):
        fi = int(fname.split()[-1])
        train_ids = [str(p) for p in cv[fname]["Train"]]
        avail = [p for p in train_ids if (wsi / f"{p}.pt").exists()]
        picks = rng.choice(avail, size=min(args.k, len(avail)), replace=False)

        # Pool patches from the sampled training patients, then form each prototype as the
        # MEAN OF A RANDOM SUBSET. Single random patches were the first attempt and were
        # wrong: k-means centroids are averages of many patches and so have std ~0.026,
        # while individual patches carry full patch-level variance at std ~0.38. An arm
        # seeded with 15x-overdispersed vectors would differ from k-means in scale as well
        # as in structure, and the control would not isolate the clustering.
        #
        # Averaging a random subset matches both the scale and the averaging, leaving the
        # grouping rule -- by morphological similarity, or at random -- as the only
        # difference. This is the exact transposition of the random-gene-set control, where
        # a pathway score is the mean of biologically grouped genes and the control is the
        # mean of randomly grouped ones.
        pool = []
        for pid in picks:
            obj = torch.load(wsi / f"{pid}.pt", map_location="cpu", weights_only=False)
            x = obj["features"] if isinstance(obj, dict) else obj
            x = torch.as_tensor(x).float()
            if x.ndim == 3:
                x = x.squeeze(0)
            pool.append(x)
        pool = torch.cat(pool, dim=0)
        per = max(2, pool.shape[0] // args.k)                 # ~ k-means cluster size
        vecs = [pool[rng.choice(pool.shape[0], size=per, replace=False)].mean(0)
                for _ in range(args.k)]
        C = torch.stack(vecs)
        assert C.shape == (args.k, C.shape[1]), C.shape
        torch.save(C, out / f"centroids_fold_{fi}.pt")
        print(f"  fold {fi}: {C.shape[0]} prototypes x {C.shape[1]}d from {len(avail)} training "
              f"patients | mean {C.mean():+.4f} std {C.std():.4f}")

    print(f"\nwrote {args.k} random-patch centroids per fold to {out}")
    print("Point paths.processed_dir at this directory's parent's parent so the trainer "
          "finds them\ninstead of recomputing k-means.")


if __name__ == "__main__":
    main()
