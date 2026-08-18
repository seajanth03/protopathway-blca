"""
collect_sweep.py
================

Read every run under C:/Users/gonli/pp/sweep and report the diagnostic that the
sweep exists to answer: can the gene branch fit its training data at all?

The reported quantity is max TRAIN C-index. Validation columns are shown for
context but MUST NOT be used to select a configuration -- selecting on val would
stack a second selection bias on top of the checkpoint-selection bias already
inherited from SurvPath. See sweep_gene_branch.ps1 for the pre-specified rule.

Reference points, from the existing 5-fold runs on the published reference graph:
    gene-only   max train C 0.554 - 0.575   (underfitting: cannot fit seen data)
    image-only  max train C 0.646 - 0.716
Decision threshold: gene-only train C-index > ~0.60 means the branch responds to
optimisation; still <= ~0.60 across the whole sweep means it is limited by the
input representation (one scalar per gene), not by hyperparameters.

Usage:  python collect_sweep.py [--sweep-dir C:/Users/gonli/pp/sweep]
"""

import argparse
import json
import re
from pathlib import Path

import pandas as pd

EPOCH_RE = re.compile(
    r'Epoch\s+(\d+)/(\d+) \| Train Loss: ([\d.]+), C-idx: ([\d.]+) \| '
    r'Val Loss: ([\d.]+), C-idx: ([\d.]+)'
)
GENE_ONLY_TRAIN_C = (0.554, 0.575)
IMAGE_ONLY_TRAIN_C = (0.646, 0.716)
THRESHOLD = 0.60


def parse_log(path):
    """Return {fold_idx: [(epoch, train_loss, train_c, val_loss, val_c), ...]}."""
    folds, cur = {}, None
    for line in path.read_text(encoding='utf8', errors='ignore').splitlines():
        m = EPOCH_RE.search(line)
        if not m:
            continue
        ep = int(m.group(1))
        if ep == 1:
            cur = []
            folds[len(folds)] = cur
        if cur is not None:
            cur.append((ep, float(m.group(3)), float(m.group(4)),
                        float(m.group(5)), float(m.group(6))))
    return folds


def summarise(run_dir):
    logs = list(run_dir.rglob('training_log.txt'))
    if not logs:
        return None
    folds = parse_log(logs[0])
    if not folds:
        return None
    rows = []
    for fi, rec in folds.items():
        tc = [r[2] for r in rec]
        vc = [r[4] for r in rec]
        tl = [r[1] for r in rec]
        best_i = tc.index(max(tc))
        # did training-set fit still improve in the last quarter of the run?
        q = max(1, len(tc) // 4)
        still_climbing = max(tc[-q:]) >= max(tc) - 1e-9
        rows.append(dict(
            fold=fi, epochs=len(rec),
            max_train_c=max(tc), end_train_c=tc[-1],
            epoch_at_max_train=rec[best_i][0],
            max_val_c=max(vc),
            train_loss_start=tl[0], train_loss_end=tl[-1],
            still_climbing=still_climbing,
        ))
    df = pd.DataFrame(rows)
    return dict(
        run=run_dir.name,
        n_folds=len(df),
        max_train_c=round(df.max_train_c.mean(), 4),
        end_train_c=round(df.end_train_c.mean(), 4),
        epoch_at_max=int(df.epoch_at_max_train.mean()),
        max_val_c=round(df.max_val_c.mean(), 4),
        loss_drop=round((df.train_loss_start - df.train_loss_end).mean(), 3),
        still_climbing=bool(df.still_climbing.any()),
        done=(run_dir / 'DONE').exists(),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sweep-dir', default='C:/Users/gonli/pp/sweep')
    args = ap.parse_args()
    root = Path(args.sweep_dir)
    if not root.exists():
        raise SystemExit(f'no sweep dir at {root}')

    rows = [s for d in sorted(root.iterdir()) if d.is_dir()
            for s in [summarise(d)] if s]
    if not rows:
        raise SystemExit('no runs with a training_log.txt yet')

    df = pd.DataFrame(rows).sort_values('max_train_c', ascending=False)
    pd.set_option('display.width', 200)
    print(df.to_string(index=False))

    best = df.iloc[0]
    print(f"\nbaseline gene-only  max train C : {GENE_ONLY_TRAIN_C[0]:.3f} - {GENE_ONLY_TRAIN_C[1]:.3f}")
    print(f"image-only          max train C : {IMAGE_ONLY_TRAIN_C[0]:.3f} - {IMAGE_ONLY_TRAIN_C[1]:.3f}")
    print(f"best in sweep       max train C : {best.max_train_c:.4f}  ({best.run})")
    print()
    if best.max_train_c > THRESHOLD:
        print(f"VERDICT: train C-index {best.max_train_c:.4f} > {THRESHOLD}. The branch DOES respond to "
              f"optimisation.\n         The published gene-only number reflects an under-trained network. "
              f"Every arm\n         with a gene branch needs re-running before the ontology comparison "
              f"is meaningful.")
    else:
        print(f"VERDICT: train C-index {best.max_train_c:.4f} <= {THRESHOLD} across the whole sweep. "
              f"The branch is\n         REPRESENTATION-limited, not hyperparameter-limited. One scalar per "
              f"gene node\n         carries too little for the GNN to fit. This justifies the architecture "
              f"changes\n         (learned gene embeddings, wider readout) and is itself a reportable "
              f"finding.")
    if df.still_climbing.any():
        climbing = ', '.join(df[df.still_climbing].run)
        print(f"\nNOTE: still improving at the epoch cap: {climbing}\n"
              f"      Re-run these with a longer schedule before concluding anything about them.")

    out = root / 'sweep_summary.csv'
    df.to_csv(out, index=False)
    print(f"\nwrote {out}")


if __name__ == '__main__':
    main()
