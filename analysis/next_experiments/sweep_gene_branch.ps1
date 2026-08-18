# sweep_gene_branch.ps1 - diagnose whether the gene branch is capacity-limited or
# optimisation-limited, cheaply, before committing GPU to the 16-resource comparison.
#
# WHY THIS EXISTS
# The gene-only arm reaches max TRAIN C-index 0.554-0.575 on every fold while the
# image-only arm reaches 0.646-0.716. The branch cannot fit data it has already seen,
# so it is UNDERFITTING. Until that is fixed, gene_only = 0.547 is a measurement of an
# under-trained network, not of the transcriptome's prognostic value, and no ontology
# comparison built on top of it means anything.
#
# THE OBJECTIVE IS TRAIN C-INDEX, NOT VAL.
# Selecting hyperparameters on validation would stack a second selection bias on top of
# the checkpoint-selection bias already inherited from SurvPath. The question here is
# only "can this branch fit at all", which training-set performance answers on its own
# and which leaks nothing. Validation is looked at ONLY for the 2-3 survivors, in stage 4.
#
# TESTBED: KEGG-MEDICUS (628 pathways, 1,566 genes, 6,248 edges = 0.36x the reference).
# Cheapest canonical-pathway graph with a completed baseline. The winning config is
# CONFIRMED on the full Reactome+Hallmark reference before being frozen, so the incumbent
# baseline carries any home-field advantage rather than a challenger resource.
#
# PRE-SPECIFIED DECISION RULE (write this into Methods before looking at results):
#   The image branch reaches 0.65-0.72 train C-index. If after this sweep gene-only train
#   C-index still cannot exceed ~0.60, the limitation is the input representation - one
#   scalar per gene node, no gene identity - not the hyperparameters. In that case the
#   branch is reported as representation-limited, not signal-limited, and the architecture
#   changes (learned gene embeddings, wider readout) become justified.
#
# Requires the three patches applied 2026-08-08:
#   experiments/evaluate.py  - return_attention now honours visualization.save_attention_weights
#   utils/dataset.py         - PP_SKIP_WSI=1 skips the per-access WSI disk read
#   experiments/train.py     - training.folds=[...] runs a subset of folds
# Together these took gene-only epochs from ~150 s to ~14 s.
#
# Run from the ProtoPathway repo folder:
#   ..\tcga\next_experiments\sweep_gene_branch.ps1 *>&1 | Tee-Object C:\Users\gonli\pp\sweep\sweep.log

$T    = "C:/Users/gonli/OneDrive/Documents/Claude/Projects/Image/Seajanth_Image/new_analysis_2026/tcga"
$V    = "C:/Users/gonli/OneDrive/Documents/Claude/Projects/Image/Seajanth_Image/new_analysis_2026/.venv/Scripts/python.exe"
$MED  = "$T/results_kegg_medicus/processed/TCGA-BLCA"
$REF  = "$T/results/processed/TCGA-BLCA"
$WSI  = "C:/Users/gonli/pp/wsi_features_per_patient"
$OUT  = "C:/Users/gonli/pp/sweep"

New-Item -ItemType Directory -Force -Path $OUT | Out-Null
powercfg /change standby-timeout-ac 0
powercfg /change monitor-timeout-ac 0

# Gene-only: never touches WSI features, so skip the disk read entirely.
$env:PP_SKIP_WSI = '1'

function Train-Arm {
  param(
    [string]$Tag, [double]$Lr, [int]$Epochs, [int]$Patience,
    [double]$Dropout = 0.25, [int]$Hidden = 128, [int]$Layers = 3, [string]$Folds = "[0]"
  )
  $dir = "$OUT/$Tag"
  if (Test-Path "$dir/DONE") { Write-Host "  skip $Tag (already done)" -ForegroundColor DarkGray; return }
  Remove-Item -Recurse -Force $dir -EA SilentlyContinue
  Write-Host "`n>>> $Tag  lr=$Lr epochs=$Epochs patience=$Patience dropout=$Dropout hidden=$Hidden layers=$Layers folds=$Folds" -ForegroundColor Yellow
  & $V main.py train --config configs/experiments/experiment.yaml `
      dataset=TCGA-BLCA `
      paths.output_dir="$T/results_kegg_medicus" `
      output.experiments_dir="$dir" `
      input.gene_expression="$MED/gene_expression.csv" `
      input.bipartite_graph="$MED/bipartite_graph.pt" `
      input.wsi_features_dir="$WSI" `
      input.labels="$REF/labels.csv" `
      input.splits="$REF/data_splits.pkl" `
      model.branches.gene=true model.branches.wsi=false `
      model.gene_encoder.dropout=$Dropout `
      model.gene_encoder.hidden_dim=$Hidden `
      model.gene_encoder.num_layers=$Layers `
      training.learning_rate=$Lr `
      training.max_epochs=$Epochs training.patience=$Patience `
      training.folds=$Folds `
      visualization.save_attention_weights=false `
      experiment.seed=42 2>&1
  if ($LASTEXITCODE -eq 0) { New-Item -ItemType File -Force -Path "$dir/DONE" | Out-Null }
  else { Write-Host "  ### $Tag FAILED (exit $LASTEXITCODE) - continuing ###" -ForegroundColor Red }
}

# ---------------------------------------------------------------------------
# STAGE 1 - learning rate. The applied rate is 1e-5; the config's lr_gene: 1e-4
# is a dead key (train.py applies a single training.learning_rate to
# model.parameters()), so the branch has been training an order of magnitude
# slower than the config appears to claim. patience = max_epochs disables early
# stopping so the full training curve is visible.
# ~15 min per config on one fold.
# ---------------------------------------------------------------------------
Write-Host "`n=========== STAGE 1: learning rate ===========" -ForegroundColor Cyan
foreach ($lr in 1e-5, 1e-4, 3e-4, 1e-3, 3e-3) {
  Train-Arm -Tag ("s1_lr{0}" -f $lr) -Lr $lr -Epochs 60 -Patience 60
}

Write-Host "`nStage 1 complete. Collect with:  python collect_sweep.py" -ForegroundColor Green
Remove-Item Env:\PP_SKIP_WSI
