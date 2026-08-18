# run_followup.ps1 - the two questions the vocabulary sweep left open. Fold-resumable.
#
# The sweep finished with eight arms spanning 0.0112 C-index, no contrast anywhere near
# significance, and a mechanistic explanation: the pathway embedding space has an effective
# rank of 1.1 to 1.9 out of 128, so the gate and the cross-attention cannot tell one pathway
# from another and the vocabulary cannot matter. Two things follow, and neither is answerable
# from the runs already on disk.
#
# 1. HOW BIG IS RUN-TO-RUN VARIANCE?  Every arm was trained once, at seed 42. The whole
#    vocabulary comparison rests on differences of ~0.01, and nothing on disk says whether
#    re-running one arm unchanged would move it by more than that. Arm 1 repeats the Reactome
#    reference at seed 43 and changes nothing else. Folds come from data_splits.pkl, so they
#    are identical across seeds and the two runs are comparable fold by fold; the seed moves
#    initialisation, dropout and shuffling only. If the seed gap is comparable to the
#    vocabulary spread, the sweep's null result is a statement about power, not about biology.
#
#    The prototype centroids are cached per fold and are loaded rather than recomputed, so the
#    repeat inherits the k-means initialisation from seed 42. The resulting figure is a LOWER
#    BOUND on run-to-run variance and must not be reported as the whole of it.
#
# 2. DOES VOCABULARY MATTER ONCE PATHWAYS ARE REPRESENTABLE?  gene_embedding_dim feeds the
#    graph `expression_i * a learned vector_i` instead of a bare scalar, which lifts the
#    pathway space from rank 1.8 to 22.2 at 16 dimensions. Arm 2 is the curated reference
#    under that encoder; arm 3 is the random-gene-set control under the same encoder. Arm 2
#    alone would only say whether the score moved. The pair is what tests the actual claim,
#    because if curated and random still land on top of each other with a rank-22 space, the
#    vocabulary carries nothing here and the rank-1 collapse was never the reason.
#
#    ARMS 2 AND 3 ARE A MODIFIED ARCHITECTURE, NOT A REPLICATION. They must never be pooled
#    with the eight published-configuration arms or quoted as ProtoPathway's performance.
#
# WHY THIS RUNS ONE FOLD PER INVOCATION
# The first attempt lost everything but fold 0 to a power cut. train.py accumulates fold
# results in memory and writes summary.json once at the end, so an interrupted arm leaves no
# usable result no matter how many folds it finished. Here each fold is its own invocation
# writing its own summary.json, a finished fold is never repeated, and an interruption costs
# at most the fold in flight. The five per-fold results are merged into an arm-level
# summary_merged.json with the same schema the analysis scripts already read.
#
# That first attempt also showed per-epoch time rising roughly fivefold as the battery drained:
# fold 0 took 26 min on mains, fold 1 was still going 3 h 15 min later. RUN THIS ON MAINS.
#
# Sequential by design. The training process holds about 30 GB of 64 GB and the WSI feature set
# is 28 GB, so two concurrent runs page. That is the likely cause of the first kegg_legacy
# attempt dying at fold 3 epoch 27 with no traceback after its epochs went from 36 s to 440 s.
#
# Run from the ProtoPathway repo folder:
#   ..\tcga\next_experiments\run_followup.ps1 *>&1 | Tee-Object C:\Users\gonli\pp\followup\followup.log

$T       = "C:/Users/gonli/OneDrive/Documents/Claude/Projects/Image/Seajanth_Image/new_analysis_2026/tcga"
$V       = "C:/Users/gonli/OneDrive/Documents/Claude/Projects/Image/Seajanth_Image/new_analysis_2026/.venv/Scripts/python.exe"
$LAB     = "$T/results/processed/TCGA-BLCA"
$WSI_DIR = "C:/Users/gonli/pp/wsi_features_per_patient"
$OUT     = "C:/Users/gonli/pp/followup"

New-Item -ItemType Directory -Force -Path $OUT | Out-Null
powercfg /change standby-timeout-ac 0
powercfg /change standby-timeout-dc 0
powercfg /change monitor-timeout-ac 0

# Warn rather than refuse: the user may be on a UPS, or willing to accept the risk.
$bat = Get-CimInstance Win32_Battery -EA SilentlyContinue
if ($bat -and $bat.BatteryStatus -ne 2) {
  Write-Host "  WARNING: running on battery ($($bat.EstimatedChargeRemaining)%). The previous attempt" -ForegroundColor Red
  Write-Host "  slowed about fivefold and then died. Plug in. Folds already finished are kept." -ForegroundColor Red
}

# These are fusion arms, so the WSI tensors must actually be read.
Remove-Item Env:\PP_SKIP_WSI -EA SilentlyContinue

# Same paper column (Table S3, BLCA) as every arm in the sweep. Reactome ran at patience 20,
# so the seed repeat uses 20 too: a repeat that changed the stopping rule would confound the
# seed with the schedule and would answer neither question.
$LR = 1e-4; $EPOCHS = 100; $PATIENCE = 20; $DR = 0.5; $HEADS = 4
$FOLDS = 0..4

$ARMS = @(
  @{ tag="seed43_reactome";      proc="$T/results_reactome";      seed=43; emb=0
     note="Reactome reference repeated at seed 43. Published configuration." }
  @{ tag="genefix_reactome";     proc="$T/results_reactome";      seed=42; emb=16
     note="MODIFIED ARCHITECTURE: learned 16-dim gene embedding. Curated vocabulary." }
  @{ tag="genefix_random_sets";  proc="$T/results_fusion_random"; seed=42; emb=16
     note="MODIFIED ARCHITECTURE: learned 16-dim gene embedding. Random-gene-set control." }
)

foreach ($a in $ARMS) {
  $tag = $a.tag; $proc = $a.proc; $dir = "$OUT/$tag"

  if (Test-Path "$dir/summary_merged.json") {
    Write-Host "  skip $tag (merged result already present)" -ForegroundColor DarkGray; continue
  }

  Write-Host "`n=========== $tag ===========" -ForegroundColor Cyan
  Write-Host "  $($a.note)" -ForegroundColor DarkGray

  $bg = "$proc/processed/TCGA-BLCA/bipartite_graph.pt"
  if (-not (Test-Path $bg)) {
    Write-Host "  ### no bipartite graph at $bg - skipping arm ###" -ForegroundColor Red; continue
  }

  foreach ($f in $FOLDS) {
    $fdir = "$dir/fold_$f"
    $done = Get-ChildItem $fdir -Recurse -Filter summary.json -EA SilentlyContinue | Select-Object -First 1
    if ($done) {
      $c = (Get-Content $done.FullName -Raw | ConvertFrom-Json).fold_results[0].best_metric
      Write-Host ("  fold {0}: already done, C-index {1:N4}" -f $f, $c) -ForegroundColor DarkGray
      continue
    }
    # A fold directory with no summary.json is the debris of an interrupted attempt.
    Remove-Item -Recurse -Force $fdir -EA SilentlyContinue

    Write-Host (">>> fold {0}  (seed={1} emb={2}) {3}" -f $f, $a.seed, $a.emb, (Get-Date -Format 'HH:mm:ss')) -ForegroundColor Yellow
    $sw = [Diagnostics.Stopwatch]::StartNew()

    & $V main.py train --config configs/experiments/experiment.yaml `
        dataset=TCGA-BLCA `
        paths.output_dir="$proc" `
        output.experiments_dir="$fdir" `
        input.gene_expression="$proc/processed/TCGA-BLCA/gene_expression.csv" `
        input.bipartite_graph="$bg" `
        input.wsi_features_dir="$WSI_DIR" `
        input.labels="$LAB/labels.csv" `
        input.splits="$LAB/data_splits.pkl" `
        model.branches.gene=true `
        model.branches.wsi=true `
        model.gene_encoder.dropout=$DR model.gene_encoder.num_heads=$HEADS `
        model.gene_encoder.gene_embedding_dim=$($a.emb) `
        model.fusion.dropout=$DR model.fusion.num_heads=$HEADS `
        training.learning_rate=$LR training.weight_decay=1e-5 `
        training.max_epochs=$EPOCHS training.patience=$PATIENCE `
        training.folds="[$f]" `
        visualization.save_attention_weights=false `
        experiment.seed=$($a.seed) 2>&1

    if ($LASTEXITCODE -ne 0) {
      Write-Host "  ### fold $f FAILED for $tag - stopping this arm, finished folds are kept ###" -ForegroundColor Red
      break
    }
    $sj = Get-ChildItem $fdir -Recurse -Filter summary.json -EA SilentlyContinue | Select-Object -First 1
    if ($sj) {
      $c = (Get-Content $sj.FullName -Raw | ConvertFrom-Json).fold_results[0].best_metric
      Write-Host ("  fold {0}: C-index {1:N4}  [{2:N1} min]" -f $f, $c, $sw.Elapsed.TotalMinutes) -ForegroundColor Green
    } else {
      Write-Host "  ### fold $f exited 0 but wrote no summary.json ###" -ForegroundColor Red; break
    }
  }

  # Merge, but only from a complete set. A partial merge would silently become a CV result
  # computed over the folds that happened to finish, which is exactly the failure this whole
  # script exists to avoid.
  $per = @()
  foreach ($f in $FOLDS) {
    $sj = Get-ChildItem "$dir/fold_$f" -Recurse -Filter summary.json -EA SilentlyContinue | Select-Object -First 1
    if ($sj) { $per += (Get-Content $sj.FullName -Raw | ConvertFrom-Json).fold_results[0] }
  }
  if ($per.Count -ne $FOLDS.Count) {
    Write-Host ("  $tag incomplete: {0}/{1} folds. No merged result written; rerun to continue." -f $per.Count, $FOLDS.Count) -ForegroundColor Yellow
    continue
  }
  $mean = ($per | Measure-Object -Property best_metric -Average).Average
  [pscustomobject]@{
    arm           = $tag
    mean_c_index  = $mean
    fold_results  = $per
    seed          = $a.seed
    gene_embedding_dim = $a.emb
    note          = $a.note
    merged_from   = "per-fold runs under $dir/fold_*/"
  } | ConvertTo-Json -Depth 6 | Set-Content "$dir/summary_merged.json" -Encoding utf8
  Write-Host ("  {0}: mean C-index {1:N4}  (merged from 5 folds)" -f $tag, $mean) -ForegroundColor Green
}

Write-Host "`n================ follow-up summary ================" -ForegroundColor Cyan
foreach ($a in $ARMS) {
  $m = "$OUT/$($a.tag)/summary_merged.json"
  if (Test-Path $m) {
    $j = Get-Content $m -Raw | ConvertFrom-Json
    $folds = ($j.fold_results | Sort-Object fold_idx | ForEach-Object { "{0:N4}" -f $_.best_metric }) -join ", "
    Write-Host ("{0,-22} {1:N4}   folds [{2}]" -f $a.tag, $j.mean_c_index, $folds) -ForegroundColor Green
  } else {
    $n = (Get-ChildItem "$OUT/$($a.tag)" -Recurse -Filter summary.json -EA SilentlyContinue).Count
    Write-Host ("{0,-22} incomplete ({1}/5 folds)" -f $a.tag, $n) -ForegroundColor Yellow
  }
}
Write-Host "Reactome at seed 42, published config, for comparison: 0.6554" -ForegroundColor DarkGray
Write-Host "genefix_* arms are a MODIFIED ARCHITECTURE and must not be pooled with the sweep." -ForegroundColor Yellow
Write-Host "Then: python ..\tcga\next_experiments\followup_analysis.py" -ForegroundColor DarkGray
