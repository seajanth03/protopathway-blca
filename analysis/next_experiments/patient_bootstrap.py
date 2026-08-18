"""
Patient-level bootstrap confidence intervals for the cross-validated concordance index.

    python patient_bootstrap.py --out ../../../Results

WHY THIS EXISTS
Every interval reported so far is built from five numbers, one per fold, so it describes
variation between folds and is estimated on four degrees of freedom. That is a legitimate
quantity but it is not the one most readers assume, and with five points the interval is wide
and unstable. A patient-level bootstrap asks a different question: how much would the estimate
move if we had drawn a different sample of patients from the same population?

This became computable only when the evaluate pass was run, because it needs one risk score per
patient. Training writes checkpoints and a fold summary and nothing else.

DESIGN
Patients are resampled WITHIN each fold, never across folds. Pooling patients across folds
would compare people scored by different checkpoints, which is not a valid ranking problem: the
concordance index counts comparable pairs, and a pair split across two folds was never ordered
by a single model. So each replicate resamples each fold independently, computes that fold's
concordance, and averages the five. The bootstrap distribution is therefore of the same
quantity the study reports, the mean of five per-fold values.

Folds where a resample happens to contain no comparable pair are skipped for that replicate,
which is rare at these fold sizes but is counted and reported.

VALIDATION
Before bootstrapping, the script recomputes each fold's concordance from the saved predictions
and compares it against the value the evaluation run recorded. A mismatch means the risk score
sign convention or the censoring flag has been misread, and the script says so rather than
reporting a confident interval around a wrong number.
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sksurv.metrics import concordance_index_censored

PP_ROOT = Path(r"C:\Users\gonli\pp")
PAPER_CONFIG = PP_ROOT / "paper_config"

# The genomics-only arm at the published configuration was trained under sweep/ rather than
# paper_config/ because it started life as the last stage of the hyperparameter sweep. Scanning
# only paper_config/ therefore silently excluded the one arm that every fusion-versus-genomics
# contrast needs, so the bootstrap could price the vocabulary contrasts -- all of which are
# nulls -- and none of the branch contrasts, which are the study's largest effects.
EXTRA_ARMS = {
    "gene_only": PP_ROOT / "sweep" / "s25_paper_geneonly",
}
N_BOOT = 2000
SEED = 42


def fold_cindex(df):
    """Concordance for one fold. Higher risk_score must mean shorter survival."""
    ev = df["event"].to_numpy().astype(bool)
    if ev.sum() == 0:
        return None
    c = concordance_index_censored(ev, df["survival_time"].to_numpy(), df["risk_score"].to_numpy())
    return c[0]


def load_arm(eval_dir):
    folds = {}
    for f in sorted(eval_dir.glob("predictions_fold_*.csv")):
        i = int(re.search(r"predictions_fold_(\d+)", f.name).group(1))
        folds[i] = pd.read_csv(f)
    return folds


def recorded_values(eval_dir):
    """Per-fold concordance as the evaluation run recorded it, for validation."""
    j = eval_dir / "cv_metrics.json"
    if not j.exists():
        return {}
    d = json.loads(j.read_text(encoding="utf8"))
    # evaluate.py nests these as {"per_fold": {"fold_0": {"c_index": ...}, ...}}. An earlier
    # version of this function only scanned top-level keys, so it silently found nothing and
    # every arm passed validation without being validated. Walk the structure instead.
    out = {}

    def walk(node):
        if not isinstance(node, dict):
            return
        for k, v in node.items():
            m = re.fullmatch(r"fold_?(\d+)", str(k))
            if m and isinstance(v, dict):
                for kk in ("c_index", "concordance", "cindex"):
                    if kk in v:
                        out[int(m.group(1))] = float(v[kk])
                        break
            elif m and isinstance(v, (int, float)):
                out[int(m.group(1))] = float(v)
            elif isinstance(v, dict):
                walk(v)

    walk(d)
    return out


def bootstrap(folds, n_boot=N_BOOT, seed=SEED):
    rng = np.random.default_rng(seed)
    means, skipped = [], 0
    idx = {i: np.arange(len(df)) for i, df in folds.items()}
    for _ in range(n_boot):
        vals = []
        for i, df in folds.items():
            take = rng.choice(idx[i], size=len(idx[i]), replace=True)
            c = fold_cindex(df.iloc[take])
            if c is None:
                skipped += 1
            else:
                vals.append(c)
        if vals:
            means.append(np.mean(vals))
    return np.array(means), skipped


def paired_bootstrap(folds_a, folds_b, n_boot=N_BOOT, seed=SEED):
    """
    Patient-level bootstrap of the DIFFERENCE between two arms.

    The two arms scored the same patients on the same folds, so the contrast should be paired at
    the patient level, not just at the fold level. Each replicate draws one set of patient
    indices per fold and applies that SAME draw to both arms, so a patient who is resampled
    twice is counted twice for both. Resampling the arms independently would break the pairing
    and inflate the interval towards the unpaired case, which is the error the fold-level
    analysis was already written to avoid.

    Returns (differences, n_paired_patients). Difference is mean_c(a) - mean_c(b).
    """
    rng = np.random.default_rng(seed)
    aligned = {}
    for i in sorted(set(folds_a) & set(folds_b)):
        a = folds_a[i].set_index("patient_id")
        b = folds_b[i].set_index("patient_id")
        common = a.index.intersection(b.index)
        if len(common) == 0:
            continue
        aligned[i] = (a.loc[common].reset_index(), b.loc[common].reset_index())

    n_pat = sum(len(a) for a, _ in aligned.values())
    diffs = []
    for _ in range(n_boot):
        va, vb = [], []
        for i, (a, b) in aligned.items():
            take = rng.choice(np.arange(len(a)), size=len(a), replace=True)
            ca, cb = fold_cindex(a.iloc[take]), fold_cindex(b.iloc[take])
            if ca is not None and cb is not None:
                va.append(ca)
                vb.append(cb)
        if va:
            diffs.append(np.mean(va) - np.mean(vb))
    return np.array(diffs), n_pat


def contrasts(arm_folds, n_boot, out_dir):
    """Paired patient-level bootstrap for every pair of arms that has evaluation data."""
    names = sorted(arm_folds)
    if len(names) < 2:
        return
    rows = []
    print("\nPaired patient-level contrasts:")
    for ia in range(len(names)):
        for ib in range(ia + 1, len(names)):
            a, b = names[ia], names[ib]
            d, n_pat = paired_bootstrap(arm_folds[a], arm_folds[b], n_boot)
            if not len(d):
                continue
            lo, hi = np.percentile(d, [2.5, 97.5])
            # two-sided bootstrap p: how often the difference sits on the other side of zero
            p = 2 * min((d <= 0).mean(), (d >= 0).mean())
            rows.append({
                "arm_a": a, "arm_b": b, "n_paired_patients": n_pat,
                "delta": round(float(d.mean()), 4),
                "ci_low": round(float(lo), 4), "ci_high": round(float(hi), 4),
                "ci_width": round(float(hi - lo), 4),
                "boot_p": round(float(min(p, 1.0)), 4),
                "n_boot": n_boot,
            })
            print(f"  {a} - {b}: {d.mean():+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]  p={min(p, 1.0):.3f}")
    if rows:
        out = Path(out_dir).resolve() / "tables" / "T26_paired_patient_bootstrap.csv"
        out.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(out, index=False)
        print(f"Wrote {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="../../../Results")
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    args = ap.parse_args()

    rows = []
    arm_folds = {}
    candidates = [(d.name, d) for d in sorted(PAPER_CONFIG.iterdir()) if d.is_dir()]
    candidates += [(name, d) for name, d in sorted(EXTRA_ARMS.items()) if d.is_dir()]

    for arm_name, arm_dir in candidates:
        evs = list(arm_dir.glob("*/evaluation"))
        if not evs:
            print(f"  {arm_name:16} no evaluation/, skipped")
            continue
        eval_dir = evs[0]
        folds = load_arm(eval_dir)
        if len(folds) != 5:
            print(f"  {arm_name:16} only {len(folds)}/5 folds, skipped")
            continue

        observed = {i: fold_cindex(df) for i, df in folds.items()}
        rec = recorded_values(eval_dir)
        if not rec:
            print(f"  {arm_name:16} no per-fold values found in cv_metrics.json; "
                  f"cannot validate, not bootstrapping")
            continue
        bad = [i for i in observed if i in rec and abs(observed[i] - rec[i]) > 1e-3]
        if bad:
            print(f"  {arm_name:16} VALIDATION FAILED on folds {bad}")
            for i in bad:
                print(f"      fold {i}: recomputed {observed[i]:.4f} vs recorded {rec[i]:.4f}")
            print("      risk-score sign or event flag misread; not bootstrapping this arm")
            continue

        point = float(np.mean([v for v in observed.values() if v is not None]))
        boots, skipped = bootstrap(folds, args.n_boot)
        lo, hi = np.percentile(boots, [2.5, 97.5])

        per_fold = [observed[i] for i in sorted(observed)]
        fold_se = float(np.std(per_fold, ddof=1) / np.sqrt(len(per_fold)))

        rows.append({
            "arm": arm_name,
            "n_patients": int(sum(len(d) for d in folds.values())),
            "mean_c_index": round(point, 4),
            "boot_ci_low": round(float(lo), 4),
            "boot_ci_high": round(float(hi), 4),
            "boot_ci_width": round(float(hi - lo), 4),
            "boot_se": round(float(np.std(boots, ddof=1)), 4),
            "fold_se": round(fold_se, 4),
            "fold_ci_width": round(2 * 2.776 * fold_se, 4),
            "n_boot": args.n_boot,
            "folds_skipped": skipped,
            "validated_against_cv_metrics": bool(rec),
        })
        arm_folds[arm_name] = folds
        print(f"  {arm_name:16} {point:.4f}  bootstrap 95% CI [{lo:.4f}, {hi:.4f}]"
              f"  (fold-based CI width {2 * 2.776 * fold_se:.4f})")

    if not rows:
        print("\nNo arm had a complete evaluation/ directory. Run `main.py evaluate` first.")
        return

    out = Path(args.out).resolve() / "tables" / "T25_patient_bootstrap.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"\nWrote {out}")

    contrasts(arm_folds, args.n_boot, args.out)


if __name__ == "__main__":
    main()
