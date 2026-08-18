#!/usr/bin/env python3
"""
Does the TRANSCRIPTOME carry survival signal, independent of ProtoPathway's gene branch?

    set NUMBA_CACHE_DIR=%TEMP%\numba_cache
    python expression_signal_test.py --emb ../../../Results/figures/F6_embeddings.npz \
        --expr ../assets/raw_inputs/TCGA-BLCA/rna_clean.csv --run <dir> --out ../../../Results

WHY THIS EXISTS
---------------
T10 found no incremental survival signal in the genomic branch's 128-d embedding. That
was reported as "the genomic branch adds no survival information", which overreaches: the
embedding is the OUTPUT of an encoder shown, in the same study, to be unable to fit its
training data. Absence of signal in a degraded projection is not absence of signal in the
data it was projected from.

This script asks the question at the level of the data. X is the expression matrix
itself, never touched by the model. If

    pdCor(expression, survival | image) > 0   while   pdCor(gene_embedding, survival | image) ~ 0

then the transcriptome carries incremental prognostic information that ProtoPathway's
gene branch fails to extract. That is a claim about the ARCHITECTURE, and a far more
useful finding than a claim about the biology.

If both are null, the stronger statement is defensible -- but only then.

NOTES
-----
Expression is analysed both at full dimension and after PCA. Euclidean distances
concentrate in ~5,000 dimensions, which weakens distance correlation; the PCA view is
the better-powered test and both are reported rather than one being chosen after the fact.
The image embedding used for conditioning is fold-corrected, as everywhere else; the
expression matrix needs no such correction because it is not model-derived.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from pdcor_test import (SEED, decorrelate_fold, dmat, pdcor_diff_bootstrap,
                        pdcor_perm_test, u_center, uprod)
from batch_test import dcor_perm_test


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb", required=True)
    ap.add_argument("--expr", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-perm", type=int, default=4999)
    ap.add_argument("--n-boot", type=int, default=2000,
                    help="replicates for the pdCor difference bootstrap (T30)")
    ap.add_argument("--n-pca", type=int, default=50)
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

    expr = pd.read_csv(args.expr, index_col=0)
    expr.index = expr.index.astype(str)
    common = [p for p in df["patient_id"] if p in expr.index]
    print(f"{len(df)} patients with embeddings; {len(common)} also in the expression matrix")
    sel = df["patient_id"].isin(common).values
    df, G_raw, I_raw = df[sel].reset_index(drop=True), G_raw[sel], I_raw[sel]
    X = expr.loc[df["patient_id"]].values.astype(float)
    print(f"expression matrix: {X.shape[0]} patients x {X.shape[1]} genes")

    Xs = StandardScaler().fit_transform(X)
    Xp = PCA(n_components=args.n_pca, random_state=SEED).fit_transform(Xs)
    var = PCA(n_components=args.n_pca, random_state=SEED).fit(Xs).explained_variance_ratio_.sum()
    print(f"PCA({args.n_pca}) retains {var * 100:.1f}% of variance\n")

    folds = df["fold"].values
    G, I = decorrelate_fold(G_raw, folds), decorrelate_fold(I_raw, folds)
    T, E = df["survival_time"].values.astype(float), df["event"].values.astype(float)
    ev = E > 0.5
    print(f"{int(ev.sum())} uncensored patients drive the censoring-free tests\n")

    rows = []

    def add_marg(label, A, B, note=""):
        obs, p = dcor_perm_test(A, B, args.n_perm)
        print(f"  {label:52} dCor={obs:+.5f}  p={p:.4f}{'  *' if p < 0.05 else ''}")
        rows.append({"test": label, "stat": round(obs, 5), "perm_p": round(p, 4),
                     "n": len(B), "note": note})

    def add_part(label, A, B, Z, note=""):
        obs, p = pdcor_perm_test(A, B, Z, args.n_perm)
        print(f"  {label:52} {obs:+.5f}  p={p:.4f}{'  *' if p < 0.05 else ''}")
        rows.append({"test": label, "stat": round(obs, 5), "perm_p": round(p, 4),
                     "n": len(B), "note": note})

    Tv = T[ev].reshape(-1, 1)
    print("Marginal: does expression relate to survival time at all? (uncensored only)")
    add_marg("expression (all genes) vs time", Xs[ev], Tv, "full dimension")
    add_marg(f"expression (PCA{args.n_pca}) vs time", Xp[ev], Tv, "better powered")
    add_marg("gene EMBEDDING vs time", G[ev], Tv, "for comparison, from T9")
    add_marg("image embedding vs time", I[ev], Tv, "for comparison")

    print("\nPARTIAL: incremental over morphology (uncensored only) -- THE TEST")
    add_part("pdCor(expression all genes, time | image)", Xs[ev], Tv, I[ev],
             "signal in the DATA beyond morphology")
    add_part(f"pdCor(expression PCA{args.n_pca}, time | image)", Xp[ev], Tv, I[ev],
             "signal in the DATA beyond morphology")
    add_part("pdCor(gene EMBEDDING, time | image)", G[ev], Tv, I[ev],
             "signal the BRANCH retains, from T10")

    print("\nHow much of the expression matrix does the branch's embedding preserve?")
    add_marg(f"expression (PCA{args.n_pca}) vs gene embedding", Xp, G, "")
    add_marg(f"expression (PCA{args.n_pca}) vs image embedding", Xp, I, "comparison")

    # The two statistics above are the section's whole argument: signal present in the
    # DATA against signal retained by the BRANCH, on the same patients, against the same
    # survival times, conditioned on the same image embedding. Reporting p = 0.035 beside
    # p = 0.939 and calling the gap the finding infers a difference from a difference in
    # significance. Test the difference.
    print("\nTHE DIFFERENCE, tested directly (patient-level bootstrap):")
    diff_rows = []
    for label, A, note in [
        (f"pdCor(expression PCA{args.n_pca}, time | image) - pdCor(gene embedding, time | image)",
         Xp, "the section's central claim"),
        ("pdCor(expression all genes, time | image) - pdCor(gene embedding, time | image)",
         Xs, "full dimension, same comparison"),
    ]:
        r = pdcor_diff_bootstrap(A[ev], G[ev], Tv, I[ev], n_boot=args.n_boot)
        star = "  *" if (r["ci_lo"] > 0 or r["ci_hi"] < 0) else ""
        print(f"  {label}\n      diff={r['observed']:+.5f}  95% CI "
              f"[{r['ci_lo']:+.5f}, {r['ci_hi']:+.5f}]  p={r['boot_p']:.4f}{star}")
        diff_rows.append({"test": label, "stat": round(r["observed"], 5),
                          "ci_lo": round(r["ci_lo"], 5), "ci_hi": round(r["ci_hi"], 5),
                          "boot_p": round(r["boot_p"], 4), "n": r["n"],
                          "n_boot": r["n_boot"], "note": note})

    out = Path(args.out) / "tables" / "T12_expression_signal.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"\nwrote {out}")

    out_d = Path(args.out) / "tables" / "T30_pdcor_difference.csv"
    pd.DataFrame(diff_rows).to_csv(out_d, index=False)
    print(f"wrote {out_d}")
    print("\nIf expression shows incremental signal where the embedding does not, the finding "
          "is\nabout the ARCHITECTURE failing to extract it -- not about the biology being absent.")


if __name__ == "__main__":
    main()
