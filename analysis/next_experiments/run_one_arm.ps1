# run_one_arm.ps1 - train a single named arm, safe to run alongside another training process.
#
#   ..\tcga\next_experiments\run_one_arm.ps1 reactome
#
# WHY THIS EXISTS
# The queue runner processes arms one at a time, but the machine is nowhere near saturated:
# measured during a live arm, the trainer used about 1.5 of 20 logical cores and the GPU sat
# at 49 per cent with 1.7 GB of 8 GB in use. Two arms fit comfortably.
#
# The one thing that did NOT fit was memory, and the cause was our own cache. utils/dataset.py
# holds every patient's WSI tensor in the process, about 29 GB, which left 16.9 GB free and no
# room for a second process to build its own copy.
#
# PP_NO_WSI_CACHE=1 turns that off. The files are then served by the operating system's page
# cache, which is SHARED between processes, so two trainers read one copy in memory rather
# than holding one each. The in-process cache was duplicating what the OS already does and was
# actively preventing this.
#
# Expect each arm to run somewhat slower than it would alone while gaining most of a second
# arm's throughput. Do not run more than two at once: GPU memory is 8 GB and each arm takes
# roughly 1.7 GB, but the CPU-side data path is the real limit and a third would contend.

param([Parameter(Mandatory=$true)][string]$Tag)

$T       = "C:/Users/gonli/OneDrive/Documents/Claude/Projects/Image/Seajanth_Image/new_analysis_2026/tcga"
$V       = "C:/Users/gonli/OneDrive/Documents/Claude/Projects/Image/Seajanth_Image/new_analysis_2026/.venv/Scripts/python.exe"
$LAB     = "$T/results/processed/TCGA-BLCA"
$WSI_DIR = "C:/Users/gonli/pp/wsi_features_per_patient"
$OUT     = "C:/Users/gonli/pp/paper_config"

# same definitions as run_all_paper_config.ps1
$ARMS = @{
  biocarta      = @{ proc="$T/results_fusion_biocarta"; gene=$true  }
  c1_positional = @{ proc="$T/results_fusion_c1";       gene=$true  }
  random_sets   = @{ proc="$T/results_fusion_random";   gene=$true  }
  reactome      = @{ proc="$T/results_reactome";        gene=$true  }
  kegg_medicus  = @{ proc="$T/results_kegg_medicus";    gene=$true  }
  kegg_legacy   = @{ proc="$T/results_kegg_legacy";     gene=$true  }
  wsi_only      = @{ proc="$T/results_reactome";        gene=$false }
}
if (-not $ARMS.ContainsKey($Tag)) { Write-Host "unknown arm: $Tag" -ForegroundColor Red; exit 1 }
$a = $ARMS[$Tag]; $dir = "$OUT/$Tag"
if (Test-Path "$dir/DONE") { Write-Host "$Tag already done" -ForegroundColor DarkGray; exit 0 }

$bg = "$($a.proc)/processed/TCGA-BLCA/bipartite_graph.pt"
if (-not (Test-Path $bg)) { Write-Host "no bipartite graph at $bg" -ForegroundColor Red; exit 1 }

$env:PP_NO_WSI_CACHE = '1'          # share the OS page cache instead of caching per process
if (-not $a.gene) { $env:PP_SKIP_WSI = '1' } else { $env:PP_SKIP_WSI = '' }

Write-Host "`n=========== $Tag (parallel, cache off) ===========" -ForegroundColor Cyan
Remove-Item -Recurse -Force $dir -EA SilentlyContinue
& $V main.py train --config configs/experiments/experiment.yaml `
    dataset=TCGA-BLCA `
    paths.output_dir="$($a.proc)" `
    output.experiments_dir="$dir" `
    input.gene_expression="$($a.proc)/processed/TCGA-BLCA/gene_expression.csv" `
    input.bipartite_graph="$bg" `
    input.wsi_features_dir="$WSI_DIR" `
    input.labels="$LAB/labels.csv" `
    input.splits="$LAB/data_splits.pkl" `
    model.branches.gene=$($a.gene.ToString().ToLower()) `
    model.branches.wsi=true `
    model.gene_encoder.dropout=0.5 model.gene_encoder.num_heads=4 `
    model.fusion.dropout=0.5 model.fusion.num_heads=4 `
    training.learning_rate=1e-4 training.weight_decay=1e-5 `
    training.max_epochs=100 training.patience=20 `
    visualization.save_attention_weights=false `
    experiment.seed=42 2>&1

if ($LASTEXITCODE -eq 0) {
  # Training saves checkpoints only; predictions and the attention chain need a separate pass.
  # See the note in run_all_paper_config.ps1. DONE means trained AND evaluated.
  $ck = (Get-ChildItem $dir -Directory -EA SilentlyContinue | Select-Object -First 1)
  if ($ck) {
    $ecfg = Join-Path $ck.FullName "config_eval.yaml"
    (Get-Content (Join-Path $ck.FullName "config.yaml")) -replace '^\s*save_attention_weights:\s*\w+\s*$', '  save_attention_weights: true' |
      Set-Content $ecfg -Encoding utf8
    & $V main.py evaluate --checkpoint-dir $ck.FullName --config $ecfg 2>&1
    if ($LASTEXITCODE -ne 0) { Write-Host "  ### evaluate FAILED for $Tag ###" -ForegroundColor Red }
  }
  New-Item -ItemType File -Force -Path "$dir/DONE" | Out-Null
  $sj = Get-ChildItem $dir -Recurse -Filter summary.json -EA SilentlyContinue | Select-Object -First 1
  if ($sj) { Write-Host ("  {0}: mean C-index {1:N4}" -f $Tag, ((Get-Content $sj.FullName -Raw|ConvertFrom-Json).mean_c_index)) -ForegroundColor Green }
} else { Write-Host "  ### $Tag FAILED ###" -ForegroundColor Red }
$env:PP_NO_WSI_CACHE = ''
$env:PP_SKIP_WSI = ''
