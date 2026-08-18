#!/usr/bin/env python3
"""
Distance-correlation analysis of the branch embeddings.

    set NUMBA_CACHE_DIR=%TEMP%\numba_cache
    python dcor_analysis.py --emb ../../../Results/figures/F6_embeddings.npz \
                            --run <experiment_dir> --out ../../../Results

WHY, ON TOP OF THE C-INDEX
--------------------------
The concordance index measures what the survival head manages to EXPLOIT. Distance
correlation measures what is PRESENT in the embedding, whatever the head does with it,
and unlike a correlation coefficient it is zero if and only if the variables are
independent -- so it detects non-linear dependence a C-index or a linear probe cannot.

The analysis that matters is the partial one. pdCor(gene, outcome | image) is the
dependence between the genomic embedding and survival AFTER removing everything the
image embedding already explains. That is precisely the question "does the genomic
branch contribute anything?", asked of the representation rather than of the model:

    C-index delta ~ 0  AND  pdCor > 0   ->  information present, architecture cannot use
                                            it. The representation-limited claim, measured.
    C-index delta ~ 0  AND  pdCor ~ 0   ->  the branch adds nothing beyond
                                            morphology. A stronger negative than a null
                                            C-index, because non-linear dependence is
                                            excluded too.

THREE THINGS THIS SCRIPT IS CAREFUL ABOUT
-----------------------------------------
1. BIAS. The classical dCor statistic is not zero under independence at finite n -- on
   200 independent samples it returns ~0.19. Everything here uses the unbiased
   U-statistic dCor^2 (which may be negative) and a permutation test for significance.
   Raw dCor values must never be read as effect sizes without that.

2. FOLD STRUCTURE. Each patient is embedded by the checkpoint of its held-out fold, and
   fold identity is predictable from the gene embedding with 100% accuracy. Left
   uncorrected, dCor would largely measure which model produced the vector. Embeddings
   are centred and scaled within fold first, and the uncorrected values are reported
   alongside so the size of the artefact is visible.

3. CIRCULARITY. Testing the embedding against the model's own risk score is close to
   circular, since the risk score is computed from that embedding. The outcome used
   here is the ACTUAL survival data. Censoring is handled two ways, both reported:
   all patients with Y = (time, event), and uncensored patients only with Y = time.
"""

import argparse
from pathlib import Path

import dcor
import numpy as np
import pandas as pd

from pdcor_test import dcor2u_perm_test, decorrelate_fold

SEED = 42
N_PERM = 4999


def ucenter_dcor2(X, Y):
    """Unbiased distance correlation squared. Zero in expectation under independence."""
    return float(dcor.u_distance_correlation_sqr(X, Y))


def perm_p(X, Y, stat_fn=None, n_perm=N_PERM, rng=None):
    """Observed unbiased dCor^2 plus a permutation p-value FOR THAT STATISTIC.

    Until 2026-08-12 this function reported obs = u_distance_correlation_sqr(X, Y) but
    returned dcor.independence.distance_covariance_test(...).pvalue, which permutes the
    biased V-statistic distance COVARIANCE. The number in the table and the number
    testing it were therefore different objects, and T9 and T12 carried two p-values for
    identical statistics -- image vs time [events only] is +0.03367 at p = 0.031 in T9
    and p = 0.0014 in T12, a 22x gap on the same 156 patients.

    dcor2u_perm_test permutes the reported statistic. It is no slower than the old call:
    U-centering commutes with permutation, so each replicate is a symmetric reindex of
    Y's U-centred matrix plus one O(n^2) inner product, with no distance matrix rebuilt.

    stat_fn is retained for call-site compatibility and must be ucenter_dcor2 or None.
    """
    if stat_fn not in (None, ucenter_dcor2):
        raise ValueError("perm_p now permutes the unbiased dCor^2 it reports; "
                         "a different stat_fn would reintroduce the estimator mismatch.")
    return dcor2u_perm_test(X, Y, n_perm=n_perm, seed=SEED)


def partial_dcor(X, Y, Z):
    """Distance correlation between X and Y with Z partialled out."""
    return float(dcor.partial_distance_correlation(X, Y, Z))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb", required=True, help="F6_embeddings.npz from make_umaps.py")
    ap.add_argument("--run", required=True, help="experiment dir, for predictions_fold_*.csv")
    ap.add_argument("--out", required=True, help="Results dir")
    ap.add_argument("--n-perm", type=int, default=N_PERM)
    args = ap.parse_args()

    d = np.load(args.emb, allow_pickle=True)
    emb = pd.DataFrame({"patient_id": d["patient_id"].astype(str), "fold": d["fold"]})
    G_raw, I_raw = d["gene"], d["image"]

    preds = pd.concat([pd.read_csv(f) for f in
                       sorted((Path(args.run) / "evaluation").glob("predictions_fold_*.csv"))],
                      ignore_index=True)
    preds["patient_id"] = preds["patient_id"].astype(str)
    emb = emb.merge(preds[["patient_id", "survival_time", "event"]], on="patient_id", how="left")
    keep = emb[["survival_time", "event"]].notna().all(axis=1).values
    emb, G_raw, I_raw = emb[keep].reset_index(drop=True), G_raw[keep], I_raw[keep]
    folds = emb["fold"].values

    G, I = decorrelate_fold(G_raw, folds), decorrelate_fold(I_raw, folds)
    T = emb["survival_time"].values.astype(float)
    E = emb["event"].values.astype(float)
    Y_all = np.column_stack([T, E])
    ev = E > 0.5
    print(f"{len(emb)} patients, {int(ev.sum())} events, {len(emb) - int(ev.sum())} censored\n")

    rng = np.random.default_rng(SEED)
    rows = []

    def add(label, X, Y, note=""):
        obs, p = perm_p(X, Y, ucenter_dcor2, args.n_perm, rng)
        rows.append({"test": label, "unbiased_dcor2": round(obs, 5),
                     "perm_p": round(p, 4), "n": len(Y), "note": note})
        print(f"  {label:52} dCor2u={obs:+.5f}  p={p:.4f}  {note}")

    print("Dependence with actual survival, fold-corrected embeddings:")
    add("image  vs (time, event)", I, Y_all)
    add("gene   vs (time, event)", G, Y_all)
    add("image  vs time [events only]", I[ev], T[ev].reshape(-1, 1))
    add("gene   vs time [events only]", G[ev], T[ev].reshape(-1, 1))

    print("\nSame tests WITHOUT fold correction (shows the artefact's size):")
    add("image  vs (time, event)  [uncorrected]", I_raw, Y_all, "compare above")
    add("gene   vs (time, event)  [uncorrected]", G_raw, Y_all, "compare above")

    print("\nBranch redundancy:")
    add("image  vs gene", I, G, "how much the two branches share")

    # Is the (time, event) association driven by WHEN people die, or by WHO is
    # censored? Censoring in TCGA tracks enrolment site and follow-up duration, so an
    # embedding that predicts the event indicator may be reading batch, not biology.
    print("\nIs it survival time, or the censoring pattern?")
    add("image  vs event indicator only", I, E.reshape(-1, 1))
    add("gene   vs event indicator only", G, E.reshape(-1, 1))

    # Partial distance correlation lives in pdcor_test.py -> T10. Calling
    # dcor.partial_distance_correlation inside a permutation loop here recomputed every
    # distance matrix per iteration and did not finish; T10 precomputes the U-centred
    # matrices and permutes by reindexing, which is ~1000x cheaper and validated against
    # the reference implementation. Keeping one copy avoids two numbers that can drift.
    print("\nPartial distance correlation: see T10_partial_distance_correlation.csv")

    out = Path(args.out) / "tables" / "T9_distance_correlation.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"\nwrote {out}")
    print("\nReading guide: unbiased dCor^2 is zero in expectation under independence and "
          "CAN be negative.\nA negative value is evidence of no dependence, not of anti-dependence. "
          "Judge by perm_p,\nnot by the sign or magnitude alone.")


if __name__ == "__main__":
    main()
