# run_all.ps1: Reactome vs KEGG ablation on TCGA-BLCA, end to end (optimised).
# Run from the ProtoPathway repo folder with the venv active:
#   cd .../new_analysis_2026/ProtoPathway
#   ..\.venv\Scripts\Activate.ps1
#   ..\tcga\kegg_experiment\run_all.ps1 *>&1 | Tee-Object ..\tcga\kegg_experiment\run.log
#
# SPEED FIXES (the previous run was ~2h/fold because the loader re-reads every WSI
# file from disk every epoch, and the files were on OneDrive):
#   - WSI features MOVED once to a local, off-OneDrive folder (no rehydration; OS-cacheable).
#   - Early stopping turned on (training.patience=10) + max_epochs capped at 40. Same for
#     every arm, so the comparison stays fair. (Prev config: patience=100 = never stops.)
#   - Duplicated 87GB per-arm WSI copies deleted.
# Keep the machine awake for the whole run (Settings > Power > sleep = Never, or run:
#   powercfg /change standby-timeout-ac 0 ).

$EXP   = "C:/Users/gonli/OneDrive/Documents/Claude/Projects/Image/Seajanth_Image/new_analysis_2026/tcga/kegg_experiment"
$TCGA  = "C:/Users/gonli/OneDrive/Documents/Claude/Projects/Image/Seajanth_Image/new_analysis_2026/tcga"
$WSI   = "C:/Users/gonli/pp/wsi_features_per_patient"   # local, off OneDrive
$LAB   = "$TCGA/results/processed/TCGA-BLCA/labels.csv"
$SPL   = "$TCGA/results/processed/TCGA-BLCA/data_splits.pkl"

$arms = @(
  @{ proc = "results_reactome";     short = "reactome"; cfg = "pg_reactome.yaml" },
  @{ proc = "results_kegg_medicus"; short = "medicus";  cfg = "pg_kegg_medicus.yaml" },
  @{ proc = "results_kegg_legacy2"; short = "legacy";   cfg = "pg_kegg_legacy.yaml" }
)

function Check([string]$label) {
  if ($LASTEXITCODE -ne 0) {
    Write-Host "`n### FAILED at: $label (exit $LASTEXITCODE). Stopping. ###" -ForegroundColor Red
    exit $LASTEXITCODE
  }
}

Write-Host "`n[0/5] One-time data prep: reclaim duplicates + move WSI features off OneDrive..." -ForegroundColor Cyan
# delete the 87GB of per-arm duplicate copies
foreach ($a in $arms) {
  $dup = "$TCGA/$($a.proc)/processed/TCGA-BLCA/wsi_features_per_patient"
  if (Test-Path $dup) { Remove-Item -Recurse -Force $dup; Write-Host "  reclaimed $dup" -ForegroundColor DarkGray }
}
# move the canonical features to a short local path off OneDrive (once)
if (-not (Test-Path $WSI)) {
  New-Item -ItemType Directory -Force -Path "C:/Users/gonli/pp" | Out-Null
  $canon = "$TCGA/results/processed/TCGA-BLCA/wsi_features_per_patient"
  if (-not (Test-Path $canon)) { Write-Host "### Canonical WSI features not found at $canon ###" -ForegroundColor Red; exit 1 }
  Write-Host "  moving 29GB off OneDrive to $WSI (one time, be patient)..." -ForegroundColor DarkGray
  Move-Item $canon $WSI
}
$nfeat = (Get-ChildItem $WSI -Filter *.pt | Measure-Object).Count
Write-Host "  WSI features ready at $WSI ($nfeat .pt files)" -ForegroundColor DarkGray
if ($nfeat -lt 300) { Write-Host "### Expected ~359 feature files, found $nfeat. Stopping. ###" -ForegroundColor Red; exit 1 }

Write-Host "`n[1/5] Building gene->pathway graphs (pathway source is the only difference)..." -ForegroundColor Cyan
foreach ($a in $arms) {
  python main.py preprocess genes --config "$EXP/$($a.cfg)" 2>&1
  Check "preprocess genes: $($a.short)"
}

Write-Host "`n[2/5] Training all arms (seed=42, shared features/splits, early stopping, identical hyperparameters)..." -ForegroundColor Cyan
foreach ($a in $arms) {
  Write-Host "  -> $($a.short)" -ForegroundColor Yellow
  python main.py train --config configs/experiments/experiment.yaml `
    dataset=TCGA-BLCA `
    paths.output_dir="$TCGA/$($a.proc)" `
    output.experiments_dir="C:/Users/gonli/pp/$($a.short)" `
    input.wsi_features_dir="$WSI" `
    input.labels="$LAB" `
    input.splits="$SPL" `
    training.max_epochs=40 `
    training.patience=10 `
    experiment.seed=42 2>&1
  Check "train: $($a.short)"
}

Write-Host "`n[3/5] Evaluating all arms + copying results back into the project..." -ForegroundColor Cyan
foreach ($a in $arms) {
  $expDir = Get-ChildItem "C:/Users/gonli/pp/$($a.short)" -Directory | Sort-Object LastWriteTime | Select-Object -Last 1
  Write-Host "  -> $($a.short) : $($expDir.Name)" -ForegroundColor Yellow
  python main.py evaluate --checkpoint-dir $expDir.FullName 2>&1
  Check "evaluate: $($a.short)"
  $dst = "$TCGA/$($a.proc)/eval"
  New-Item -ItemType Directory -Force -Path $dst | Out-Null
  Copy-Item "$($expDir.FullName)/evaluation/cv_metrics.json" $dst -Force -ErrorAction SilentlyContinue
  Copy-Item "$($expDir.FullName)/evaluation/cv_summary.txt"  $dst -Force -ErrorAction SilentlyContinue
}

Write-Host "`n[4/5] Comparison" -ForegroundColor Cyan
python "$EXP/compare.py" 2>&1

Write-Host "`n[5/5] Done. comparison.csv in kegg_experiment/. Checkpoints under C:/Users/gonli/pp/<arm>/." -ForegroundColor Green
