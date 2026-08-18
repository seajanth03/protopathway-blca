# run_next2.ps1 - wave 2, driven by what wave 1 actually found.
#
# Wave 1 result: shuffling the expression matrix cost 0.0125 C-index (0.6372 -> 0.6247),
# roughly 3x the full-vs-wsi_only gap. So the gene branch is NOT ignoring its input. But
# shuffled (0.6247) came in BELOW wsi_only (0.6329), i.e. random gene data is worse than no
# gene data, which is why the net benefit of the branch is only +0.004.
#
# Two gaps that wave 1 did not close:
#   A. Wave 1 ran only the FULL model on DSS/PFI. Whether the gene branch matters MORE on a
#      cleaner endpoint needs wsi_only on those endpoints. Without it the DSS arm is
#      descriptive only. This is the cheapest information available and it runs first.
#   B. The shuffle contrast rests on ONE permutation. One draw can be lucky. Extra seeds turn
#      5 paired fold-deltas into 25 and are the only cheap way to move p=0.154.
#
# Arms, in value order. Stop after any of them; results are on disk as each finishes.
#   1. wsi_only + DSS        ~4-6 h   <- could change the project's direction
#   2. wsi_only + PFI        ~4-6 h
#   3-6. shuffled seeds 1235..1238, full model, OS   ~4-6 h each
#
# Run from the ProtoPathway repo folder with the venv active:
#   ..\tcga\next_experiments\run_next2.ps1 *>&1 | Tee-Object C:\Users\gonli\pp\run_next2.log
#
# Do NOT set $ErrorActionPreference='Stop'. Log outside OneDrive.

$NEXT = "C:/Users/gonli/OneDrive/Documents/Claude/Projects/Image/Seajanth_Image/new_analysis_2026/tcga/next_experiments"
$TCGA = "C:/Users/gonli/OneDrive/Documents/Claude/Projects/Image/Seajanth_Image/new_analysis_2026/tcga"
$PROC = "$TCGA/results_reactome"
$WSI  = "C:/Users/gonli/pp/wsi_features_per_patient"
$SPL  = "$TCGA/results/processed/TCGA-BLCA/data_splits.pkl"
$LAB  = "$TCGA/results/processed/TCGA-BLCA/labels.csv"
$EP   = "$PROC/processed/TCGA-BLCA/endpoints"

function Check([string]$label) {
  if ($LASTEXITCODE -ne 0) {
    Write-Host "`n### FAILED at: $label (exit $LASTEXITCODE). Stopping. ###" -ForegroundColor Red
    exit $LASTEXITCODE
  }
}

powercfg /change standby-timeout-ac 0
powercfg /change monitor-timeout-ac 0

# ---------------------------------------------------------------------------
# Gap A: is the gene branch worth more on a cleaner endpoint?
# Same model.branches settings as the wave-1 wsi_only arm, but on DSS / PFI labels.
# Compare against the wave-1 full-model numbers: dss 0.6429, pfi 0.6193.
# ---------------------------------------------------------------------------
$endpoints = @(
  @{ name = "dss"; labels = "$EP/labels_dss.csv"; splits = "$EP/data_splits_dss.pkl" },
  @{ name = "pfi"; labels = "$EP/labels_pfi.csv"; splits = "$EP/data_splits_pfi.pkl" }
)

$i = 1
foreach ($e in $endpoints) {
  Write-Host "`n[$i/6] wsi_only + $($e.name)" -ForegroundColor Yellow
  python main.py train --config configs/experiments/experiment.yaml `
    dataset=TCGA-BLCA `
    paths.output_dir="$PROC" `
    output.experiments_dir="C:/Users/gonli/pp/wsi_only_$($e.name)" `
    input.gene_expression="$PROC/processed/TCGA-BLCA/gene_expression.csv" `
    input.wsi_features_dir="$WSI" `
    input.labels="$($e.labels)" `
    input.splits="$($e.splits)" `
    model.branches.gene=false `
    model.branches.wsi=true `
    training.max_epochs=40 `
    training.patience=10 `
    experiment.seed=42 2>&1
  Check "train: wsi_only_$($e.name)"
  $i++
}

# ---------------------------------------------------------------------------
# Gap B: replicate the shuffle contrast across independent permutations.
# Everything identical to the wave-1 shuffled_genes arm except the permutation seed.
# ---------------------------------------------------------------------------
foreach ($seed in 1235, 1236, 1237, 1238) {
  Write-Host "`n[$i/6] shuffled_genes seed $seed" -ForegroundColor Yellow

  python "$NEXT/make_shuffled_genes.py" --seed $seed 2>&1
  Check "make_shuffled_genes --seed $seed"

  python main.py train --config configs/experiments/experiment.yaml `
    dataset=TCGA-BLCA `
    paths.output_dir="$PROC" `
    output.experiments_dir="C:/Users/gonli/pp/shuffled_genes_$seed" `
    input.gene_expression="$PROC/processed/TCGA-BLCA/gene_expression_shuffled_$seed.csv" `
    input.wsi_features_dir="$WSI" `
    input.labels="$LAB" `
    input.splits="$SPL" `
    model.branches.gene=true `
    model.branches.wsi=true `
    training.max_epochs=40 `
    training.patience=10 `
    experiment.seed=42 2>&1
  Check "train: shuffled_genes_$seed"
  $i++
}

Write-Host "`n[6/6] Comparison" -ForegroundColor Cyan
python "$NEXT/collect_next2.py" 2>&1

Write-Host "`nDone. next2_results.csv in next_experiments/." -ForegroundColor Green
