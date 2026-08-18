# run_ablation.ps1: is the gene-pathway branch actually contributing on BLCA?
# Trains two single-branch ablations on the SAME splits/features/seed as the main runs,
# on the Reactome cohort, then compares against the full model (results_reactome, 0.637).
#
# Run from the ProtoPathway repo folder with the venv active:
#   cd .../new_analysis_2026/ProtoPathway
#   ..\.venv\Scripts\Activate.ps1
#   ..\tcga\kegg_experiment\run_ablation.ps1 *>&1 | Tee-Object ..\tcga\kegg_experiment\run_ablation.log

$EXP  = "C:/Users/gonli/OneDrive/Documents/Claude/Projects/Image/Seajanth_Image/new_analysis_2026/tcga/kegg_experiment"
$TCGA = "C:/Users/gonli/OneDrive/Documents/Claude/Projects/Image/Seajanth_Image/new_analysis_2026/tcga"
$WSI  = "C:/Users/gonli/pp/wsi_features_per_patient"
$LAB  = "$TCGA/results/processed/TCGA-BLCA/labels.csv"
$SPL  = "$TCGA/results/processed/TCGA-BLCA/data_splits.pkl"
$PROC = "$TCGA/results_reactome"    # has the gene graph; WSI is shared

# gene / wsi branch flags per ablation
$abl = @(
  @{ short = "wsi_only";  gene = "false"; wsi = "true"  },
  @{ short = "gene_only"; gene = "true";  wsi = "false" }
)

function Check([string]$label) {
  if ($LASTEXITCODE -ne 0) {
    Write-Host "`n### FAILED at: $label (exit $LASTEXITCODE). Stopping. ###" -ForegroundColor Red
    exit $LASTEXITCODE
  }
}

Write-Host "`n[1/3] Training single-branch ablations (seed=42, same splits/features)..." -ForegroundColor Cyan
foreach ($a in $abl) {
  Write-Host "  -> $($a.short)  (gene=$($a.gene), wsi=$($a.wsi))" -ForegroundColor Yellow
  python main.py train --config configs/experiments/experiment.yaml `
    dataset=TCGA-BLCA `
    paths.output_dir="$PROC" `
    output.experiments_dir="C:/Users/gonli/pp/$($a.short)" `
    input.wsi_features_dir="$WSI" `
    input.labels="$LAB" `
    input.splits="$SPL" `
    model.branches.gene=$($a.gene) `
    model.branches.wsi=$($a.wsi) `
    training.max_epochs=40 `
    training.patience=10 `
    experiment.seed=42 2>&1
  Check "train: $($a.short)"
}

Write-Host "`n[2/3] Evaluating + copying results back into the project..." -ForegroundColor Cyan
foreach ($a in $abl) {
  $expDir = Get-ChildItem "C:/Users/gonli/pp/$($a.short)" -Directory | Sort-Object LastWriteTime | Select-Object -Last 1
  Write-Host "  -> $($a.short) : $($expDir.Name)" -ForegroundColor Yellow
  python main.py evaluate --checkpoint-dir $expDir.FullName 2>&1
  Check "evaluate: $($a.short)"
  $dst = "$TCGA/results_reactome/eval_$($a.short)"
  New-Item -ItemType Directory -Force -Path $dst | Out-Null
  Copy-Item "$($expDir.FullName)/evaluation/cv_metrics.json" $dst -Force -ErrorAction SilentlyContinue
}

Write-Host "`n[3/3] Comparison (full vs WSI-only vs gene-only)" -ForegroundColor Cyan
python "$EXP/compare_ablation.py" 2>&1
Write-Host "`nDone. ablation.csv in kegg_experiment/." -ForegroundColor Green
