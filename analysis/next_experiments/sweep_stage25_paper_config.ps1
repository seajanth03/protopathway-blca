# sweep_stage25_paper_config.ps1 - the faithful replication that has not yet been run.
#
# WHY
# Supplementary Table S3 of the ProtoPathway paper gives per-cohort hyperparameters. The
# repo's shipped default config is the BRCA/COADREAD/HNSC group, NOT the BLCA group, so
# running repo defaults on BLCA silently reproduces a different cohort's configuration.
# Five settings differ from the paper's BLCA column in every arm reported so far:
#
#   hyperparameter              paper (BLCA)   what we ran
#   Encoder learning rate       1e-4           1e-5      <- 10x too low
#   Max epochs                  100            40
#   Gene encoder dropout        0.5            0.25
#   Fusion dropout              0.5            0.25
#   Fusion attention heads      4              2
#
# The learning rate is the serious one. configs carry lr_gene: 0.0001 and lr_wsi: 0.0001 --
# exactly the paper's BLCA value -- but experiments/train.py:351-361 is an if/else whose two
# bodies are identical and both apply a single training.learning_rate to model.parameters().
# The per-branch keys are never read, so every run silently fell back to 1e-5. That is a bug
# in the released repo, not a choice made here, and it must be stated in the write-up.
#
# TARGETS (paper, BLCA):   full model 0.645     gene-only 0.604
# CURRENT (our runs):      full model 0.6372    gene-only 0.5473
#
# Gene-only runs FIRST: it is the cheaper arm (~2 h vs ~9 h) and it is the one the whole
# question turns on. If gene-only recovers toward 0.604 under the paper's settings, then the
# branch was under-trained after all and every gene-bearing arm needs re-running before the
# ontology comparison means anything. If it stays near 0.55, the underfitting result stands
# and is now established against the authors' own configuration rather than ours.
#
# Self-queuing: waits for stage 2's final run to finish so the two do not contend for the
# 8 GB of VRAM on the 4070.
#
# Run from the ProtoPathway repo folder:
#   ..\tcga\next_experiments\sweep_stage25_paper_config.ps1 *>&1 | Tee-Object C:\Users\gonli\pp\sweep\stage25.log

$T   = "C:/Users/gonli/OneDrive/Documents/Claude/Projects/Image/Seajanth_Image/new_analysis_2026/tcga"
$V   = "C:/Users/gonli/OneDrive/Documents/Claude/Projects/Image/Seajanth_Image/new_analysis_2026/.venv/Scripts/python.exe"
$REF = "$T/results_reactome/processed/TCGA-BLCA"      # Reactome+Hallmark reference graph
$LAB = "$T/results/processed/TCGA-BLCA"                # labels + splits
# NOTE: do not name this $WSI. PowerShell variable names are case-insensitive, so a
# function parameter named $Wsi silently shadows a script-level $WSI, and "$WSI" then
# interpolates the boolean instead of the path. That is exactly what broke the first
# attempt: every run received input.wsi_features_dir=False and died in os.listdir.
$WSI_DIR = "C:/Users/gonli/pp/wsi_features_per_patient"
$OUT = "C:/Users/gonli/pp/sweep"

# --- wait for stage 2 to release the GPU -----------------------------------
# The first attempt timed out and proceeded anyway. That was wrong twice over: the
# machine had merely gone to sleep (s2_hidden256 spans 18.7 h of wall clock for ~32 min
# of compute), and proceeding risks two trainings contending for 8 GB of VRAM. Wait long
# enough to survive an overnight sleep, and if it still has not finished, EXIT rather
# than start.
$deadline = (Get-Date).AddHours(24)
while (-not (Test-Path "$OUT/s2_maxcap/DONE")) {
  if ((Get-Date) -gt $deadline) {
    Write-Host "Stage 2 has not finished after 24 h. Exiting WITHOUT starting, to avoid GPU contention." -ForegroundColor Red
    Write-Host "Check stage 2, then re-run this script." -ForegroundColor Red
    exit 1
  }
  Write-Host ("[{0}] waiting for stage 2 (s2_maxcap) to finish..." -f (Get-Date -Format 'MM-dd HH:mm')) -ForegroundColor DarkGray
  Start-Sleep -Seconds 120
}
Write-Host "`nGPU clear. Starting stage 2.5." -ForegroundColor Cyan

powercfg /change standby-timeout-ac 0
powercfg /change monitor-timeout-ac 0

# --- the paper's BLCA column ------------------------------------------------
$LR      = 1e-4
$EPOCHS  = 100
$PATIENCE= 50
$DR_GENE = 0.5
$DR_FUSE = 0.5
$H_GENE  = 4
$H_FUSE  = 4

function Train-Paper {
  # Parameter names deliberately avoid $Wsi / $Gene so they cannot shadow $WSI_DIR.
  param([string]$Tag, [bool]$UseGene, [bool]$UseWsi)
  $dir = "$OUT/$Tag"
  if (Test-Path "$dir/DONE") { Write-Host "  skip $Tag" -ForegroundColor DarkGray; return }
  Remove-Item -Recurse -Force $dir -EA SilentlyContinue
  # Only skip the WSI disk read when the WSI branch is actually off.
  if (-not $UseWsi) { $env:PP_SKIP_WSI = '1' } else { Remove-Item Env:\PP_SKIP_WSI -EA SilentlyContinue }
  if (-not (Test-Path $WSI_DIR)) { Write-Host "  ### $WSI_DIR missing - aborting ###" -ForegroundColor Red; return }
  Write-Host "`n>>> $Tag  gene=$UseGene wsi=$UseWsi  lr=$LR epochs=$EPOCHS dr_gene=$DR_GENE dr_fusion=$DR_FUSE heads=$H_GENE/$H_FUSE" -ForegroundColor Yellow
  & $V main.py train --config configs/experiments/experiment.yaml `
      dataset=TCGA-BLCA `
      paths.output_dir="$T/results_reactome" `
      output.experiments_dir="$dir" `
      input.gene_expression="$REF/gene_expression.csv" `
      input.bipartite_graph="$REF/bipartite_graph.pt" `
      input.wsi_features_dir="$WSI_DIR" `
      input.labels="$LAB/labels.csv" `
      input.splits="$LAB/data_splits.pkl" `
      model.branches.gene=$($UseGene.ToString().ToLower()) `
      model.branches.wsi=$($UseWsi.ToString().ToLower()) `
      model.gene_encoder.dropout=$DR_GENE `
      model.gene_encoder.num_heads=$H_GENE `
      model.fusion.dropout=$DR_FUSE `
      model.fusion.num_heads=$H_FUSE `
      training.learning_rate=$LR `
      training.weight_decay=1e-5 `
      training.max_epochs=$EPOCHS training.patience=$PATIENCE `
      visualization.save_attention_weights=false `
      experiment.seed=42 2>&1
  if ($LASTEXITCODE -eq 0) { New-Item -ItemType File -Force -Path "$dir/DONE" | Out-Null }
  else { Write-Host "  ### $Tag FAILED (exit $LASTEXITCODE) - continuing ###" -ForegroundColor Red }
  Remove-Item Env:\PP_SKIP_WSI -EA SilentlyContinue
}

Write-Host "`n=========== STAGE 2.5: paper's exact BLCA configuration, all 5 folds ===========" -ForegroundColor Cyan
Train-Paper -Tag "s25_paper_geneonly" -UseGene $true -UseWsi $false   # target 0.604, ~2 h
Train-Paper -Tag "s25_paper_full"     -UseGene $true -UseWsi $true    # target 0.645, ~9 h

Write-Host "`nStage 2.5 complete." -ForegroundColor Green
Write-Host "Compare against paper BLCA: full 0.645, gene-only 0.604" -ForegroundColor Green
Write-Host "and against our 40-epoch/1e-5 runs: full 0.6372, gene-only 0.5473" -ForegroundColor Green
