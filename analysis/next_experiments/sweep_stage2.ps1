# sweep_stage2.ps1 - capacity and regularisation, after stage 1 ruled out learning rate.
#
# STAGE 1 RESULT (fold 0, KEGG-MEDICUS, gene-only, 60 epochs, early stopping disabled):
#   lr        max train C
#   1e-5        0.5522     <- the rate actually applied in every published arm
#   1e-4        0.5462
#   3e-4        0.5507
#   1e-3        0.5562     <- best
#   3e-3        0.5367     (train loss ROSE by 6.03 - diverged, so the range is bracketed)
# Total spread across a 300x range of learning rates: 0.0195, which is SMALLER than the
# 0.0200 same-config rerun gap measured from the two shuffled_genes runs. The ordering is
# therefore meaningless; every learning rate gives the same answer. Nothing approaches the
# image branch's 0.646-0.716. No run was still improving at the 60-epoch cap, so schedule
# is ruled out too.
#
# WHAT STAGE 1 DID NOT TEST: regularisation and capacity. dropout=0.25 on a model that is
# already underfitting is the obvious remaining suspect, and width/depth were fixed at
# 128/3. This stage removes every constraint in turn and then all at once.
#
# THE DECISIVE CONFIG IS s2_maxcap: dropout 0, weight_decay 0, hidden 256, 4 layers.
# A ~400k-parameter network with no regularisation should be able to MEMORISE 289 training
# patients and drive train C-index toward 1.0 if its input carries anything that
# distinguishes them. If it still cannot pass ~0.60, the input representation - one scalar
# per gene node, no gene identity - is destroying patient-level information before the GNN
# ever sees it. That is the finding, and it is a much stronger claim than a null C-index.
#
# Run from the ProtoPathway repo folder:
#   ..\tcga\next_experiments\sweep_stage2.ps1 *>&1 | Tee-Object C:\Users\gonli\pp\sweep\stage2.log

$T   = "C:/Users/gonli/OneDrive/Documents/Claude/Projects/Image/Seajanth_Image/new_analysis_2026/tcga"
$V   = "C:/Users/gonli/OneDrive/Documents/Claude/Projects/Image/Seajanth_Image/new_analysis_2026/.venv/Scripts/python.exe"
$MED = "$T/results_kegg_medicus/processed/TCGA-BLCA"
$REF = "$T/results/processed/TCGA-BLCA"
$WSI = "C:/Users/gonli/pp/wsi_features_per_patient"
$OUT = "C:/Users/gonli/pp/sweep"

powercfg /change standby-timeout-ac 0
powercfg /change monitor-timeout-ac 0
$env:PP_SKIP_WSI = '1'

function Train-Arm {
  param(
    [string]$Tag, [double]$Lr = 1e-3, [int]$Epochs = 60, [int]$Patience = 60,
    [double]$Dropout = 0.25, [int]$Hidden = 128, [int]$Layers = 3,
    [double]$Wd = 1e-5, [string]$Folds = "[0]"
  )
  $dir = "$OUT/$Tag"
  if (Test-Path "$dir/DONE") { Write-Host "  skip $Tag" -ForegroundColor DarkGray; return }
  Remove-Item -Recurse -Force $dir -EA SilentlyContinue
  Write-Host "`n>>> $Tag  lr=$Lr drop=$Dropout hidden=$Hidden layers=$Layers wd=$Wd" -ForegroundColor Yellow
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
      training.learning_rate=$Lr training.weight_decay=$Wd `
      training.max_epochs=$Epochs training.patience=$Patience `
      training.folds=$Folds `
      visualization.save_attention_weights=false `
      experiment.seed=42 2>&1
  if ($LASTEXITCODE -eq 0) { New-Item -ItemType File -Force -Path "$dir/DONE" | Out-Null }
  else { Write-Host "  ### $Tag FAILED (exit $LASTEXITCODE) - continuing ###" -ForegroundColor Red }
}

Write-Host "`n=========== STAGE 2: regularisation and capacity (lr fixed at 1e-3) ===========" -ForegroundColor Cyan

# regularisation off, one lever at a time
Train-Arm -Tag "s2_drop0.1"   -Dropout 0.1
Train-Arm -Tag "s2_drop0.0"   -Dropout 0.0
Train-Arm -Tag "s2_wd0"       -Dropout 0.0 -Wd 0

# capacity, one lever at a time
Train-Arm -Tag "s2_hidden256" -Dropout 0.0 -Hidden 256
Train-Arm -Tag "s2_layers4"   -Dropout 0.0 -Layers 4

# everything at once: can it memorise 289 patients?
Train-Arm -Tag "s2_maxcap"    -Dropout 0.0 -Hidden 256 -Layers 4 -Wd 0 -Epochs 100 -Patience 100

Write-Host "`nStage 2 complete. Collect with:  python collect_sweep.py" -ForegroundColor Green
Remove-Item Env:\PP_SKIP_WSI
