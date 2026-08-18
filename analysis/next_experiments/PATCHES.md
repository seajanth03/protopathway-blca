# Two code fixes: not needed for run_next.ps1, required before any LR sweep or repeated CV

`run_next.ps1` runs fine on the unpatched repo. Apply these before the *next* wave of work
(the gene_only learning-rate sweep and the 3-to-5 seed repeated CV), because without them
that wave takes weeks instead of days.

---

## Patch 1: `experiments/evaluate.py:294`. This one cost five hours of evaluation time.

```python
    return_attention = True
```

Hardcoded. It ignores `visualization.enabled` and `visualization.save_attention_weights`
in the config entirely, so every evaluation exports pathway attention over 662 pathways x
4,574 genes for every patient in every fold.

Evidence from `run_ablation.log`, both on the same box on the same day: wsi_only, gene
branch off, evaluated all 5 folds in 1 min 6 s. gene_only, gene branch on, took 5 h 11 m,
with fold 1 alone taking 2 h 32 m. The arm with *less* to compute took 280x longer,
because only it had a gene branch to export attention from.

Fix:

```python
    return_attention = bool(cfg.get('visualization', {}).get('save_attention_weights', True))
```

Then `visualization.save_attention_weights=false` gives you a fast evaluation, and you
turn it back on only for the runs where you actually want interpretability figures.

## Patch 2: `utils/dataset.py`, around line 120, in `__getitem__`

```python
        # --- WSI Features ---
        wsi_path = self.wsi_features[patient_id]
        if isinstance(wsi_path, str):
            wsi_data = torch.load(wsi_path, weights_only=False)
```

Unconditional. Every patient's WSI tensor is re-read from disk on every access of every
epoch even when the WSI branch is switched off, and `models/protopath.py` then never
touches `data.wsi_features`. In the ablation this made gene_only epochs run 130-160 s
against wsi_only's 45-90 s. Pure waste, no effect on any result.

`MultimodalDataset` does not know the branch flags, so the smallest safe fix that needs no
changes at the call sites is an environment guard:

```python
import os
_SKIP_WSI = os.environ.get('PP_SKIP_WSI') == '1'
```

then in `__getitem__`:

```python
        # --- WSI Features ---
        if _SKIP_WSI:
            wsi_feat = torch.zeros((1, 1), dtype=torch.float32)
        else:
            wsi_path = self.wsi_features[patient_id]
            ...
```

Set `$env:PP_SKIP_WSI='1'` only for gene-only runs. The patient intersection at
`dataset.py:66-75` still uses `self.wsi_features.keys()`, so N and the folds stay exactly
as they are. Verify by checking the run still reports 359 patients.

---

## Then the LR sweep is cheap

With both patches, gene_only epochs should drop to roughly 20 s and evaluation to seconds,
so three learning rates cost hours rather than a day:

```powershell
$env:PP_SKIP_WSI = '1'
foreach ($lr in 0.00001, 0.0001, 0.001) {
  python main.py train --config configs/experiments/experiment.yaml `
    dataset=TCGA-BLCA `
    paths.output_dir="$PROC" `
    output.experiments_dir="C:/Users/gonli/pp/gene_lr_$lr" `
    input.wsi_features_dir="$WSI" input.labels="$LAB" input.splits="$SPL" `
    model.branches.gene=true model.branches.wsi=false `
    training.learning_rate=$lr training.max_epochs=60 training.patience=15 `
    experiment.seed=42 2>&1
}
Remove-Item Env:\PP_SKIP_WSI
```

Note `training.max_epochs=60 training.patience=15`, deliberately looser than the ablation.
Two of the five gene_only folds peaked at epoch 1 and early-stopped at 11, which is exactly
what an under-trained branch looks like. If gene_only still lands near 0.55 across all
three learning rates with more room to train, the "gene branch is near chance" claim is
solid and no one can attribute it to optimisation.

Related: `model.gene_encoder.lr_gene` and `model.wsi_encoder.lr_wsi` in the config are dead
keys. `experiments/train.py:351-361` is an `if cfg.model.name == 'protopath'` / `else` whose
two bodies are identical, both applying a single `cfg.training.learning_rate` to
`model.parameters()`. `utils/io.py:176-177` still stamps those unused values into the
experiment directory name, so directory names claiming per-branch learning rates are lying.
Either wire them up or delete them, but do not cite them in the write-up.
