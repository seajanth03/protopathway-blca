# TCGA-BLCA: Reactome vs KEGG pathway-source ablation

Single-variable experiment. Three arms differ **only** in the gene->pathway
graph (the pathway source). Everything else is held fixed: same expression
matrix, same WSI features, same CV splits, same seed (42), same hyperparameters.

    arm            pathway base                                   ~sets
    reactome       pathways_base_d5_g3-200_j100.pkl                 662
    kegg_medicus   kegg_medicus/pathways_base_kegg_g3-200_j100      657
    kegg_legacy    kegg_legacy/pathways_base_kegg_g3-200_j100       180

`kegg_medicus` is the fair main comparison (size-matched to Reactome).
`kegg_legacy` is the sensitivity check (much smaller graph).

The downloaded checkpoints' C-index (0.6451) is only a **cross-check**. The
comparison baseline is the freshly retrained `reactome` arm below, so all three
arms are trained under one identical regime.

---

## Run order (PowerShell, from the ProtoPathway repo folder)

```powershell
# 0. Enter the repo and activate your environment
cd "C:/Users/gonli/OneDrive/Documents/Claude/Projects/Image/Seajanth_Image/new_analysis_2026/ProtoPathway"
& "../.venv/Scripts/Activate.ps1"

$EXP  = "C:/Users/gonli/OneDrive/Documents/Claude/Projects/Image/Seajanth_Image/new_analysis_2026/tcga/kegg_experiment"
$TCGA = "C:/Users/gonli/OneDrive/Documents/Claude/Projects/Image/Seajanth_Image/new_analysis_2026/tcga"
```

### 1. Build the three gene->pathway graphs (only the pathway source differs)

```powershell
python main.py preprocess genes --config "$EXP/pg_reactome.yaml"
python main.py preprocess genes --config "$EXP/pg_kegg_medicus.yaml"
python main.py preprocess genes --config "$EXP/pg_kegg_legacy.yaml"
```

Sanity check after each: open the arm's `processed/TCGA-BLCA/preprocessing_info.json`
and confirm `final_genes` is comparable across arms. If KEGG's gene coverage
collapses vs Reactome, the graph shrank for the wrong reason and the comparison
is contaminated. `kegg_medicus` should stay close to Reactome; a big drop is a
red flag, not a result.

### 2. Copy the shared, pathway-agnostic artifacts into each arm

Splits, labels, and WSI features are identical across arms and must be
byte-identical to keep folds matched. Source is your existing Reactome run.

```powershell
$src = "$TCGA/results/processed/TCGA-BLCA"
foreach ($arm in "results_reactome","results_kegg_medicus","results_kegg_legacy2") {
  $dst = "$TCGA/$arm/processed/TCGA-BLCA"
  Copy-Item "$src/labels.csv"              $dst -Force
  Copy-Item "$src/data_splits.pkl"         $dst -Force
  Copy-Item "$src/wsi_features_per_patient" $dst -Recurse -Force
}
```

### 3. Train each arm (same seed, same splits, same hyperparameters)

```powershell
foreach ($arm in "results_reactome","results_kegg_medicus","results_kegg_legacy2") {
  python main.py train --config configs/experiments/experiment.yaml `
    dataset=TCGA-BLCA `
    paths.output_dir="$TCGA/$arm" `
    output.experiments_dir="$TCGA/$arm/experiments/TCGA-BLCA" `
    experiment.name="$arm" `
    experiment.seed=42
}
```

Do **not** change any `model.*` or `training.*` value between arms. The whole
claim rests on the pathway graph being the only thing that moved.

### 4. Evaluate each arm

```powershell
foreach ($arm in "results_reactome","results_kegg_medicus","results_kegg_legacy2") {
  $exp = Get-ChildItem "$TCGA/$arm/experiments/TCGA-BLCA" -Directory | Sort-Object LastWriteTime | Select-Object -Last 1
  python main.py evaluate --checkpoint-dir $exp.FullName
}
```

### 5. Compare

```powershell
python "$EXP/compare.py"
```

Prints per-arm C-index (mean +/- SE), graph sizes, and paired per-fold deltas
vs Reactome; writes `comparison.csv`.

---

## What counts as a result

- KEGG-medicus > Reactome, positive delta consistent in sign across most
  folds: pathway ontology matters, KEGG helps.
- KEGG-medicus ~ Reactome: clean null. Still publishable ("Reactome's
  curation is not load-bearing for ProtoPathway on BLCA").
- KEGG-legacy worse: expected if it's just the smaller graph; that's why
  medicus (size-matched) is the arm that actually answers the question.

Only after BLCA round-trips cleanly does it make sense to scale to the other
four cohorts.

## Notes

- `use_precomputed_centroids: true` means `train` computes K-means centroids
  from the WSI features on fold 0 automatically; no extra step.
- `experiment.seed=42` and the shared `data_splits.pkl` keep folds identical.
  Do not regenerate splits; patient membership does not change between arms.
- Runtime: the model is tiny (480K params). On your CUDA box each arm is 5
  folds x up to 100 epochs; budget on the order of tens of minutes per arm.
  Keep the machine awake for the full loop.
