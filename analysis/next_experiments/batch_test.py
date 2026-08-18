#!/usr/bin/env python3
"""
Is the genomic branch reading batch?

    set NUMBA_CACHE_DIR=%TEMP%\numba_cache
    python batch_test.py --emb ../../../Results/figures/F6_embeddings.npz \
                         --run <experiment_dir> --out ../../../Results

BACKGROUND
----------
T9 and T10 established that the genomic embedding carries no incremental survival
information beyond morphology (pdCor = -0.012, p = 0.94 on uncensored patients), but
IS significantly associated with the censoring indicator. Censoring in TCGA is not
random: it tracks enrolment site and follow-up duration, and bulk expression is
notoriously affected by tissue source site and sequencing batch.

That gives a testable chain:

    gene embedding  ->  tissue source site  ->  censoring

TSS is the second field of the TCGA barcode (TCGA-<TSS>-<participant>), so it needs no
extra download. The decisive test is the partial one:

    pdCor(gene, censoring | TSS) ~ 0   ->  TSS fully explains the association. The
                                          branch is reading batch, not biology.
    pdCor(gene, censoring | TSS) > 0   ->  something beyond site is driving it.

Categorical variables are one-hot encoded; Euclidean distance on a one-hot vector is a
valid metric (sqrt(2) between distinct levels, 0 within), so distance correlation
applies unchanged.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from pdcor_test import (SEED, decorrelate_fold, dcor2u_perm_test, dmat,
                        pdcor_from_ucentered, pdcor_perm_test, u_center, uprod)

# The estimator this test used lived here and was described as "the classical dCor". It is
# not: it is the unbiased U-statistic dCor^2, the same quantity T9 reports. It now lives in
# pdcor_test.py so that T9, T11 and T12 cannot drift apart, and the old name is kept because
# expression_signal_test.py imports it from this module.
dcor_perm_test = dcor2u_perm_test


def onehot(labels):
    lv = sorted(set(labels))
    return np.array([[1.0 if l == v else 0.0 for v in lv] for l in labels]), lv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-perm", type=int, default=4999)
    args = ap.parse_args()

    d = np.load(args.emb, allow_pickle=True)
    df = pd.DataFrame({"patient_id": d["patient_id"].astype(str), "fold": d["fold"]})
    G_raw, I_raw = d["gene"], d["image"]

    preds = pd.concat([pd.read_csv(f) for f in
                       sorted((Path(args.run) / "evaluation").glob("predictions_fold_*.csv"))],
                      ignore_index=True)
    preds["patient_id"] = preds["patient_id"].astype(str)
    df = df.merge(preds[["patient_id", "survival_time", "event"]], on="patient_id", how="left")
    keep = df[["survival_time", "event"]].notna().all(axis=1).values
    df, G_raw, I_raw = df[keep].reset_index(drop=True), G_raw[keep], I_raw[keep]

    # TCGA barcode: TCGA-<TSS>-<participant>
    df["tss"] = df["patient_id"].str.split("-").str[1]
    folds = df["fold"].values
    G, I = decorrelate_fold(G_raw, folds), decorrelate_fold(I_raw, folds)
    E = df["event"].values.astype(float).reshape(-1, 1)
    TSS, levels = onehot(df["tss"].values)

    counts = df["tss"].value_counts()
    print(f"{len(df)} patients across {len(levels)} tissue source sites")
    print(f"  largest sites: {', '.join(f'{k} (n={v})' for k, v in counts.head(6).items())}")
    print(f"  sites with a single patient: {(counts == 1).sum()}\n")

    # Does censoring itself differ by site? If not, the chain cannot run through TSS.
    rate = df.groupby("tss")["event"].agg(["mean", "size"])
    rate = rate[rate["size"] >= 10].sort_values("mean")
    print("Event rate by site (sites with n >= 10):")
    for k, r in rate.iterrows():
        print(f"    {k}:  {r['mean']:.2f}  (n={int(r['size'])})")
    print()

    rows = []

    def add(label, X, Y, note=""):
        obs, p = dcor_perm_test(X, Y, args.n_perm)
        star = "  *" if p < 0.05 else ""
        print(f"  {label:46} dCor={obs:+.5f}  p={p:.4f}{star}")
        rows.append({"test": label, "stat": round(obs, 5), "perm_p": round(p, 4),
                     "n": len(Y), "note": note})

    print("Marginal associations:")
    add("gene embedding vs TSS", G, TSS, "is the genomic branch reading site?")
    add("image embedding vs TSS", I, TSS, "comparison")
    add("TSS vs censoring", TSS, E, "does site predict who is censored?")
    add("gene embedding vs censoring", G, E, "the association from T9")

    print("\nPARTIAL -- does the gene/censoring link survive controlling for site?")
    for label, X, Y, Z, note in [
        ("pdCor(gene,  censoring | TSS)", G, E, TSS, "~0 means site explains it"),
        ("pdCor(image, censoring | TSS)", I, E, TSS, "comparison"),
    ]:
        obs, p = pdcor_perm_test(X, Y, Z, args.n_perm)
        star = "  *" if p < 0.05 else ""
        print(f"  {label:46} {obs:+.5f}  p={p:.4f}{star}")
        rows.append({"test": label, "stat": round(obs, 5), "perm_p": round(p, 4),
                     "n": len(Y), "note": note})

    out = Path(args.out) / "tables" / "T11_batch_effect.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
