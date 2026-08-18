#!/usr/bin/env python3
"""
Does the prototype encoder beat naive pooling of the same patch features?

    python wsi_pooling_baseline.py --out ../../../Results

WHY
---
This study stress-tested the genomic branch and took the image branch on trust, which
leaves the analysis asymmetric. Every gene-side question has an image-side mirror that was
never asked, and the most important is the exact analogue of the random-gene-set control:

    genes   does grouping into curated pathways beat grouping at random?      -> no
    images  does grouping patches into K=16 learned prototypes beat pooling?  -> untested

ProtoPathway's image branch is the component that actually works -- 0.633 alone, nearly
all of the model's performance, and it reproduced at the released learning rate where the
gene branch did not. Its central claim is that a prototype bank is a better whole-slide
representation than naive aggregation. If a plain Cox model on MEAN-POOLED UNI2-h features
reaches the same 0.633, then the prototype machinery is doing what the pathway machinery
does: nothing that averaging would not.

That matters far beyond this paper. It would turn "the pathway branch does not earn its
complexity" into "neither structured representation earns its complexity" -- the same
argument on both modalities.

WHAT IS COMPARED
    mean pooling            the simplest possible whole-slide summary
    mean + max concatenated adds an extremal statistic; prototypes are often justified as
                            capturing rare informative regions that a mean washes out
    (reference) ProtoPathway image-only 0.633 published, 0.6329 our run

Same folds, same nested hyperparameter selection, same models as the expression baselines
in T13/T14, so the numbers are directly comparable across modalities.

The 29 GB of per-patient features are read once and cached to an npz; later runs are instant.
"""

import argparse
import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import xgboost as xgb
from sklearn.decomposition import PCA
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sksurv.linear_model import CoxPHSurvivalAnalysis
from sksurv.metrics import concordance_index_censored
from sksurv.util import Surv

warnings.filterwarnings("ignore")
SEED = 42
N_PCS = 16
TCGA = Path(__file__).resolve().parents[1]


def cidx(e, t, p):
    return concordance_index_censored(e.astype(bool), t, p)[0]


def pool_features(wsi_dir, cache):
    """Mean and max pool each patient's [n_patches, 1536] UNI2-h features."""
    if Path(cache).exists():
        d = np.load(cache, allow_pickle=True)
        print(f"  loaded cached pooling for {len(d['patient_id'])} patients")
        return d["patient_id"].astype(str), d["mean"], d["max"]
    pids, means, maxes = [], [], []
    files = sorted(Path(wsi_dir).glob("*.pt"))
    print(f"  pooling {len(files)} patients (reads ~29 GB, one time only)...")
    for i, f in enumerate(files):
        obj = torch.load(f, map_location="cpu", weights_only=False)
        x = obj["features"] if isinstance(obj, dict) else obj
        x = torch.as_tensor(x).float()
        if x.ndim == 3:
            x = x.squeeze(0)
        pids.append(f.stem)
        means.append(x.mean(0).numpy())
        maxes.append(x.max(0).values.numpy())
        if (i + 1) % 50 == 0:
            print(f"    {i + 1}/{len(files)}")
    pids = np.array(pids); means = np.vstack(means); maxes = np.vstack(maxes)
    np.savez_compressed(cache, patient_id=pids, mean=means, max=maxes)
    print(f"  cached to {cache}")
    return pids, means, maxes


def _ridge(Xtr, ttr, etr, Xva, a):
    m = CoxPHSurvivalAnalysis(alpha=a, n_iter=200)
    m.fit(Xtr, Surv.from_arrays(event=etr.astype(bool), time=ttr))
    return m.predict(Xva)


def _xgb(Xtr, ttr, etr, Xva, cfg):
    y = np.where(etr > 0.5, ttr, -ttr)
    p = {"objective": "survival:cox", "eta": cfg["eta"], "max_depth": cfg["max_depth"],
         "subsample": 0.8, "colsample_bytree": 0.5, "min_child_weight": cfg["mcw"],
         "lambda": 5.0, "seed": SEED, "nthread": 4, "verbosity": 0}
    return xgb.train(p, xgb.DMatrix(Xtr, label=y),
                     num_boost_round=cfg["rounds"]).predict(xgb.DMatrix(Xva))


RIDGE_GRID = list(np.logspace(-3, 3, 19))
XGB_GRID = [dict(eta=e, max_depth=d, mcw=m, rounds=200)
            for e in (0.05,) for d in (2, 3) for m in (5, 20)]


def inner_select(X, t, e, fn, grid, folds=5):
    kf = KFold(n_splits=folds, shuffle=True, random_state=SEED)
    best, bc = None, -np.inf
    for cfg in grid:
        cs = []
        for itr, iva in kf.split(X):
            try:
                p = fn(X[itr], t[itr], e[itr], X[iva], cfg)
                if np.all(np.isfinite(p)) and np.ptp(p) > 0:
                    cs.append(cidx(e[iva], t[iva], p))
            except Exception:
                pass
        if len(cs) >= folds - 1 and np.mean(cs) > bc:
            bc, best = float(np.mean(cs)), cfg
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wsi", default="C:/Users/gonli/pp/wsi_features_per_patient")
    ap.add_argument("--labels", default=str(TCGA / "results/processed/TCGA-BLCA/labels.csv"))
    ap.add_argument("--splits", default=str(TCGA / "results/processed/TCGA-BLCA/data_splits.pkl"))
    ap.add_argument("--cache", default="C:/Users/gonli/pp/wsi_pooled.npz")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    pids, mean, mx = pool_features(args.wsi, args.cache)
    lab = pd.read_csv(args.labels).set_index("case_id"); lab.index = lab.index.astype(str)
    splits = pickle.load(open(args.splits, "rb"))["CV"]
    idx = {p: i for i, p in enumerate(pids)}

    FEATS = {"mean_pool": mean, "mean+max_pool": np.hstack([mean, mx])}
    MODELS = {"ridge_cox_pca": (_ridge, RIDGE_GRID), "xgb_cox": (_xgb, XGB_GRID)}

    rows = []
    for fname, F in FEATS.items():
        row = {"features": fname, "dims": F.shape[1]}
        for mname, (fn, grid) in MODELS.items():
            vals = []
            for k in sorted(splits):
                tr = [p for p in splits[k]["Train"] if p in idx and p in lab.index]
                va = [p for p in splits[k]["Val"] if p in idx and p in lab.index]
                Xtr, Xva = F[[idx[p] for p in tr]], F[[idx[p] for p in va]]
                sc = StandardScaler().fit(Xtr)
                Xtr, Xva = sc.transform(Xtr), sc.transform(Xva)
                pca = PCA(n_components=min(N_PCS, Xtr.shape[0] - 1), random_state=SEED).fit(Xtr)
                Xtr, Xva = pca.transform(Xtr), pca.transform(Xva)
                ttr, etr = lab.loc[tr, "survival_time"].values, lab.loc[tr, "event"].values
                tva, eva = lab.loc[va, "survival_time"].values, lab.loc[va, "event"].values
                cfg = inner_select(Xtr, ttr, etr, fn, grid)
                vals.append(cidx(eva, tva, fn(Xtr, ttr, etr, Xva, cfg)) if cfg else np.nan)
            ok = [v for v in vals if not np.isnan(v)]
            row[f"{mname}_c"] = round(float(np.mean(ok)), 4)
            row[f"{mname}_se"] = round(float(np.std(ok, ddof=1) / np.sqrt(len(ok))), 4)
            row[f"{mname}_folds"] = ";".join(f"{v:.4f}" for v in vals)
            print(f"  {fname:16} {mname:16} {row[f'{mname}_c']:.4f} +/- {row[f'{mname}_se']:.4f}")
        rows.append(row)

    out = Path(args.out) / "tables" / "T17_wsi_pooling_baseline.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"\nwrote {out}")
    print("\n  reference, identical folds:")
    print("    ProtoPathway image-only, our run   0.6329")
    print("    ProtoPathway image-only, published 0.633   (Table 2, BLCA column)")
    print("    ProtoPathway full, our run         0.6372")
    print("\n  If pooling matches 0.633, the K=16 prototype bank is not earning its complexity.")


if __name__ == "__main__":
    main()
