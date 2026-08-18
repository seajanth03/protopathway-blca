# run_next.ps1 - the three arms that need no new data.
#
#   1. shuffled_genes  full model, patient-permuted expression      <- decisive control
#   2. dss             full model, disease-specific survival        <- new endpoint
#   3. pfi             full model, progression-free interval        <- new endpoint
#
# Everything else is held fixed: same WSI features, same predefined folds, same seed=42,
# same hyperparameters, same architecture. Arms are independent, so you can Ctrl+C after
# any of them and the completed results are already on disk.
#
# Budget roughly 4-6 h per arm on your box (5 folds, max 40 epochs, patience 10).
#
# Run from the ProtoPathway repo folder with the venv active:
#   cd "C:\Users\gonli\OneDrive\Documents\Claude\Projects\Image\Seajanth_Image\new_analysis_2026\ProtoPathway"
#   ..\.venv\Scripts\Activate.ps1
#   ..\tcga\next_experiments\run_next.ps1 *>&1 | Tee-Object C:\Users\gonli\pp\run_next.log
#
# Log to C:\Users\gonli\pp\, NOT into OneDrive. OneDrive grabs a handle on the file as soon
# as it appears and Tee-Object then fails with "used by another process".
#
# Do NOT set $ErrorActionPreference='Stop' - python logs to stderr and it turns the first
# INFO line into a fatal error. Exit codes are checked explicitly instead.

$NEXT = "C:/Users/gonli/OneDrive/Documents/Claude/Projects/Image/Seajanth_Image/new_analysis_2026/tcga/next_experiments"
$TCGA = "C:/Users/gonli/OneDrive/Documents/Claude/Projects/Image/Seajanth_Image/new_analysis_2026/tcga"
$PROC = "$TCGA/results_reactome"
$WSI  = "C:/Users/gonli/pp/wsi_features_per_patient"      # local copy, NOT OneDrive
$SPL  = "$TCGA/results/processed/TCGA-BLCA/data_splits.pkl"
$LAB  = "$TCGA/results/processed/TCGA-BLCA/labels.csv"
$EP   = "$PROC/processed/TCGA-BLCA/endpoints"

function Check([string]$label) {
  if ($LASTEXITCODE -ne 0) {
    Write-Host "`n### FAILED at: $label (exit $LASTEXITCODE). Stopping. ###" -ForegroundColor Red
    exit $LASTEXITCODE
  }
}

# Keep the box awake. The last run lost hours to the machine sleeping between folds.
powercfg /change standby-timeout-ac 0
powercfg /change monitor-timeout-ac 0

Write-Host "`n[0/5] Preparing inputs (CPU, seconds)..." -ForegroundColor Cyan

# create_splits.py:384 opens the output path with open(...,'wb') and does NOT create the
# parent directory, so the endpoints folder has to exist first or it dies with FileNotFoundError.
New-Item -ItemType Directory -Force -Path $EP | Out-Null

python "$NEXT/make_shuffled_genes.py" 2>&1
Check "make_shuffled_genes"

python main.py preprocess splits --config "$NEXT/cs_dss.yaml" 2>&1
Check "create_splits: dss"

python main.py preprocess splits --config "$NEXT/cs_pfi.yaml" 2>&1
Check "create_splits: pfi"

Write-Host "`n[1/5] Verifying the endpoints really changed BEFORE spending GPU hours..." -ForegroundColor Cyan
python "$NEXT/verify_labels.py" 2>&1
Check "verify_labels"

# ---------------------------------------------------------------------------
# Arm 1: shuffled-gene control. Same everything as the published full model,
# only input.gene_expression points at the permuted matrix.
# ---------------------------------------------------------------------------
Write-Host "`n[2/5] Arm 1/3: shuffled_genes (the decisive control)" -ForegroundColor Yellow
python main.py train --config configs/experiments/experiment.yaml `
  dataset=TCGA-BLCA `
  paths.output_dir="$PROC" `
  output.experiments_dir="C:/Users/gonli/pp/shuffled_genes" `
  input.gene_expression="$PROC/processed/TCGA-BLCA/gene_expression_shuffled.csv" `
  input.wsi_features_dir="$WSI" `
  input.labels="$LAB" `
  input.splits="$SPL" `
  model.branches.gene=true `
  model.branches.wsi=true `
  training.max_epochs=40 `
  training.patience=10 `
  experiment.seed=42 2>&1
Check "train: shuffled_genes"

# ---------------------------------------------------------------------------
# Arm 2: disease-specific survival. Real expression, new endpoint.
# ---------------------------------------------------------------------------
Write-Host "`n[3/5] Arm 2/3: dss (disease-specific survival)" -ForegroundColor Yellow
python main.py train --config configs/experiments/experiment.yaml `
  dataset=TCGA-BLCA `
  paths.output_dir="$PROC" `
  output.experiments_dir="C:/Users/gonli/pp/dss" `
  input.gene_expression="$PROC/processed/TCGA-BLCA/gene_expression.csv" `
  input.wsi_features_dir="$WSI" `
  input.labels="$EP/labels_dss.csv" `
  input.splits="$EP/data_splits_dss.pkl" `
  model.branches.gene=true `
  model.branches.wsi=true `
  training.max_epochs=40 `
  training.patience=10 `
  experiment.seed=42 2>&1
Check "train: dss"

# ---------------------------------------------------------------------------
# Arm 3: progression-free interval.
# ---------------------------------------------------------------------------
Write-Host "`n[4/5] Arm 3/3: pfi (progression-free interval)" -ForegroundColor Yellow
python main.py train --config configs/experiments/experiment.yaml `
  dataset=TCGA-BLCA `
  paths.output_dir="$PROC" `
  output.experiments_dir="C:/Users/gonli/pp/pfi" `
  input.gene_expression="$PROC/processed/TCGA-BLCA/gene_expression.csv" `
  input.wsi_features_dir="$WSI" `
  input.labels="$EP/labels_pfi.csv" `
  input.splits="$EP/data_splits_pfi.pkl" `
  model.branches.gene=true `
  model.branches.wsi=true `
  training.max_epochs=40 `
  training.patience=10 `
  experiment.seed=42 2>&1
Check "train: pfi"

# ---------------------------------------------------------------------------
# No `main.py evaluate` step on purpose. The splits are pure CV (splits_*.csv has only
# train/val), so evaluate re-scores the same Val fold the checkpoint was selected on and
# reproduces train's summary.json exactly. It also always exports attention weights
# (evaluate.py:294 hardcodes return_attention=True, it ignores visualization.enabled),
# which is what made the gene_only evaluation take 5 h. See PATCHES.md.
# ---------------------------------------------------------------------------
Write-Host "`n[5/5] Comparison" -ForegroundColor Cyan
python "$NEXT/collect_next.py" 2>&1

Write-Host "`nDone. next_results.csv in next_experiments/." -ForegroundColor Green
