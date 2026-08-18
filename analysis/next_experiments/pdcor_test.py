#!/usr/bin/env python3
"""
Permutation test for partial distance correlation.

    set NUMBA_CACHE_DIR=%TEMP%\numba_cache
    python pdcor_test.py --emb ../../../Results/figures/F6_embeddings.npz \
                         --run <experiment_dir> --out ../../../Results

THE QUESTION
------------
pdCor(gene, outcome | image) is the dependence between the genomic embedding and
survival after removing everything the image embedding already explains. It is the
study's central question -- "does the genomic branch add anything?" -- asked of the
representation rather than of the model, so it does not depend on the survival head
being able to exploit what is there.

WHY A HAND-ROLLED PERMUTATION
-----------------------------
Calling dcor.partial_distance_correlation inside a permutation loop recomputes all
three distance matrices every iteration; 499 permutations did not finish in ten
minutes. Only Y is permuted, and U-centering commutes with permutation, so the
U-centred matrices of X and Z -- and hence the projection of X orthogonal to Z --
are computed ONCE, and each permutation is a reindex of Y's matrix plus two O(n^2)
inner products. That is roughly three orders of magnitude cheaper.

The implementation is validated against dcor.partial_distance_correlation on the real
data before any p-value is reported; if they disagree the script refuses to continue.

Following Szekely & Rizzo (2014), Partial distance correlation with methods for
dissimilarities, Ann. Statist. 42(6).
"""

import argparse
from pathlib import Path

import dcor
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist, squareform, pdist

SEED = 42


def u_center(D):
    """U-centred distance matrix (Szekely & Rizzo 2014, eq. 2.1). Diagonal is zero."""
    n = D.shape[0]
    row = D.sum(axis=1, keepdims=True) / (n - 2)
    col = D.sum(axis=0, keepdims=True) / (n - 2)
    grand = D.sum() / ((n - 1) * (n - 2))
    U = D - row - col + grand
    np.fill_diagonal(U, 0.0)
    return U


def uprod(A, B):
    """Inner product in the Hilbert space of U-centred matrices."""
    n = A.shape[0]
    return float((A * B).sum() / (n * (n - 3)))


def dmat(X):
    X = np.atleast_2d(np.asarray(X, dtype=float))
    if X.shape[0] == 1:
        X = X.T
    return squareform(pdist(X, metric="euclidean"))


def pdcor_from_ucentered(Ua, Ub, Uc):
    """Partial distance correlation from precomputed U-centred matrices."""
    cc = uprod(Uc, Uc)
    Pa = Ua - (uprod(Ua, Uc) / cc) * Uc if cc > 0 else Ua
    Pb = Ub - (uprod(Ub, Uc) / cc) * Uc if cc > 0 else Ub
    na, nb = np.sqrt(max(uprod(Pa, Pa), 0)), np.sqrt(max(uprod(Pb, Pb), 0))
    if na <= 0 or nb <= 0:
        return 0.0
    return float(uprod(Pa, Pb) / (na * nb))


def pdcor_perm_test(X, Y, Z, n_perm=4999, seed=SEED):
    """Observed pdCor(X, Y | Z) and its permutation p-value.

    X and Z are fixed, so their U-centred matrices and the projection are computed
    once. Permuting Y is a symmetric reindex of its U-centred matrix.
    """
    Ua, Ub, Uc = u_center(dmat(X)), u_center(dmat(Y)), u_center(dmat(Z))
    obs = pdcor_from_ucentered(Ua, Ub, Uc)

    cc = uprod(Uc, Uc)
    Pa = Ua - (uprod(Ua, Uc) / cc) * Uc if cc > 0 else Ua
    na = np.sqrt(max(uprod(Pa, Pa), 0))

    rng = np.random.default_rng(seed)
    n = len(Y)
    count = 0
    for _ in range(n_perm):
        p = rng.permutation(n)
        Ubp = Ub[np.ix_(p, p)]
        Pb = Ubp - (uprod(Ubp, Uc) / cc) * Uc if cc > 0 else Ubp
        nb = np.sqrt(max(uprod(Pb, Pb), 0))
        val = uprod(Pa, Pb) / (na * nb) if (na > 0 and nb > 0) else 0.0
        count += val >= obs
    return obs, (count + 1) / (n_perm + 1)


def dcor2u_perm_test(X, Y, n_perm=4999, seed=SEED):
    """Unbiased (U-statistic) dCor^2 and a permutation p-value for THAT statistic.

    Lives here rather than in a caller so that every table reporting a marginal distance
    correlation reports the same estimator with a p-value that tests it. Until 2026-08-12
    dcor_analysis.py reported this statistic but took its p-value from
    dcor.independence.distance_covariance_test, which permutes the biased V-statistic
    distance COVARIANCE. The two disagreed by up to 22x on identical numbers: image vs
    time [events only] is +0.03367 with p = 0.031 in T9 and p = 0.0014 in T12.

    U-centering commutes with permutation and uprod(Ub_p, Ub_p) == uprod(Ub, Ub), so a
    permutation is a symmetric reindex plus one O(n^2) inner product.
    """
    Ua, Ub = u_center(dmat(X)), u_center(dmat(Y))

    def stat(A, B):
        na, nb = np.sqrt(max(uprod(A, A), 0)), np.sqrt(max(uprod(B, B), 0))
        return uprod(A, B) / (na * nb) if na > 0 and nb > 0 else 0.0

    obs = stat(Ua, Ub)
    rng = np.random.default_rng(seed)
    n = Ub.shape[0]
    cnt = 0
    for _ in range(n_perm):
        p = rng.permutation(n)
        cnt += stat(Ua, Ub[np.ix_(p, p)]) >= obs
    return obs, (cnt + 1) / (n_perm + 1)


def pdcor_diff_bootstrap(X1, X2, Y, Z, n_boot=2000, seed=SEED):
    """Bootstrap interval for pdCor(X1, Y | Z) - pdCor(X2, Y | Z).

    The manuscript's central representation claim compares two partial distance
    correlations measured on the same patients against the same Y and the same Z --
    signal in the expression MATRIX versus signal the gene BRANCH retains. Reporting
    p = 0.035 beside p = 0.939 and calling the gap the finding is a difference of
    significance, not a tested difference. This tests the difference itself.

    A permutation of Y is the wrong null here: it would test that Y is independent of
    both X's given Z, when the question is whether two possibly non-zero dependences
    are equal. A patient-level bootstrap gives an interval for the difference directly.

    Distances between patients do not change when patients are resampled, so the four
    distance matrices are computed once and each replicate is a submatrix reindex --
    O(n^2) instead of recomputing pdist on a 156 x 4999 matrix 2000 times. Resampling
    with replacement puts exact duplicates in the sample, which contribute zero
    distance; that is the standard caveat for bootstrapping a U-statistic of distances
    and it makes the interval mildly conservative rather than anti-conservative.
    """
    D1, D2, DY, DZ = dmat(X1), dmat(X2), dmat(Y), dmat(Z)
    n = D1.shape[0]

    def pdc(D_x, idx):
        g = np.ix_(idx, idx)
        return pdcor_from_ucentered(u_center(D_x[g]), u_center(DY[g]), u_center(DZ[g]))

    full = np.arange(n)
    obs = pdc(D1, full) - pdc(D2, full)

    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.choice(n, size=n, replace=True)
        diffs[b] = pdc(D1, idx) - pdc(D2, idx)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    p = 2 * min((diffs <= 0).mean(), (diffs >= 0).mean())
    return {"observed": float(obs), "ci_lo": float(lo), "ci_hi": float(hi),
            "boot_p": float(min(p, 1.0)), "n_boot": int(n_boot), "n": int(n)}


def decorrelate_fold(X, folds):
    Xc = np.array(X, dtype=float, copy=True)
    for f in np.unique(folds):
        s = folds == f
        mu, sd = Xc[s].mean(axis=0), Xc[s].std(axis=0)
        sd[sd < 1e-8] = 1.0
        Xc[s] = (Xc[s] - mu) / sd
    return Xc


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

    folds = df["fold"].values
    G, I = decorrelate_fold(G_raw, folds), decorrelate_fold(I_raw, folds)
    T, E = df["survival_time"].values.astype(float), df["event"].values.astype(float)
    ev = E > 0.5

    # Validate the fast implementation against the reference before trusting it.
    ref = float(dcor.partial_distance_correlation(G, np.column_stack([T, E]), I))
    mine = pdcor_from_ucentered(u_center(dmat(G)),
                                u_center(dmat(np.column_stack([T, E]))),
                                u_center(dmat(I)))
    print(f"validation: dcor={ref:+.6f}  ours={mine:+.6f}  diff={abs(ref - mine):.2e}")
    if abs(ref - mine) > 1e-6:
        raise SystemExit("implementations disagree - not reporting p-values")
    print()

    rows = []
    tests = [
        ("pdCor(gene,  outcome | image)", G, np.column_stack([T, E]), I, "all patients, (time, event)"),
        ("pdCor(image, outcome | gene )", I, np.column_stack([T, E]), G, "all patients, (time, event)"),
        ("pdCor(gene,  time | image) [events only]", G[ev], T[ev].reshape(-1, 1), I[ev],
         "censoring-free: the version that matters given T9"),
        ("pdCor(image, time | gene ) [events only]", I[ev], T[ev].reshape(-1, 1), G[ev],
         "censoring-free"),
    ]
    for label, X, Y, Z, note in tests:
        obs, p = pdcor_perm_test(X, Y, Z, args.n_perm)
        star = "  *" if p < 0.05 else ""
        print(f"  {label:44} {obs:+.5f}  p={p:.4f}  n={len(Y)}{star}")
        rows.append({"test": label, "pdcor": round(obs, 5), "perm_p": round(p, 4),
                     "n": len(Y), "n_perm": args.n_perm, "note": note})

    out = Path(args.out) / "tables" / "T10_partial_distance_correlation.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
