# run_all_paper_config.ps1 - every fusion arm re-run at the paper's BLCA hyperparameters.
#
# WHY EVERYTHING IS BEING RE-RUN
# Every arm reported so far trained at lr 1e-5 with 40 epochs. Supplementary Table S3 gives
# lr 1e-4, 100 epochs, dropout 0.5 and 4 attention heads for BLCA; 1e-5 appears in no column
# of that table. It is the repo's shipped default, and the per-branch lr_gene/lr_wsi keys that
# carry the paper's value are never read (train.py applies a single training.learning_rate).
#
# The cost of that is not cosmetic. Gene-only scores 0.5473 at 1e-5 and 0.6007 at 1e-4 --
# against the paper's published 0.604. Conclusions drawn from the 1e-5 arms ("the gene branch
# cannot learn", "the architecture loses the signal") were artefacts of the learning rate.
# Comparing pathway vocabularies through a branch trained at a tenth of the intended rate
# would repeat that error, so nothing is compared until every arm sits on this config.
#
# ORDER IS BY VALUE, NOT CONVENIENCE. Results land one arm at a time and the run can be
# stopped after any of them:
#   1-3  biocarta / c1_positional / random_sets   the new question: does fusion separate
#        curated pathways from chromosomal position from randomly grouped genes?
#   4-6  reactome / kegg_medicus / kegg_legacy    the comparators, so 1-3 mean something
#        and so the original Reactome-vs-KEGG question is answered on correct training
#   7    wsi_only                                 branch-ablation baseline at this config
#
# Arms 4-7 reuse bipartite graphs that already exist, so they skip preprocessing.
# Arms 1-3 need `preprocess genes` first, and that subcommand takes NO command-line
# overrides (main.py:72 vs :95), so a per-arm YAML is written instead.
#
# Roughly 9 h per full arm at ~1.5 min/epoch with early stopping, so ~55 h for all seven.
#
# Run from the ProtoPathway repo folder:
#   ..\tcga\next_experiments\run_all_paper_config.ps1 *>&1 | Tee-Object C:\Users\gonli\pp\sweep\paper_config.log

$T       = "C:/Users/gonli/OneDrive/Documents/Claude/Projects/Image/Seajanth_Image/new_analysis_2026/tcga"
$V       = "C:/Users/gonli/OneDrive/Documents/Claude/Projects/Image/Seajanth_Image/new_analysis_2026/.venv/Scripts/python.exe"
$LAB     = "$T/results/processed/TCGA-BLCA"
$WSI_DIR = "C:/Users/gonli/pp/wsi_features_per_patient"
$OUT     = "C:/Users/gonli/pp/paper_config"

New-Item -ItemType Directory -Force -Path $OUT | Out-Null
powercfg /change standby-timeout-ac 0
powercfg /change monitor-timeout-ac 0

# --- the paper's BLCA column, Table S3 ---------------------------------------
# PATIENCE is the one value here that departs from the shipped config (experiment.yaml:116
# sets 50). Replaying the per-epoch validation logs of the three arms already finished shows
# 68 per cent of all epochs ran after the fold had found its best. Simulating early stopping
# over those same logs:
#
#     patience   biocarta   c1      gene-only   epochs
#         20      0.6520    0.6600   0.6007       510
#         50      0.6564    0.6600   0.6007       978
#
# Cutting to 20 costs 0.0044 on one arm and nothing on the other two. The entire loss is
# BioCarta fold 0, which peaked at epoch 96. Run-to-run variation at a fixed config is 0.020,
# so the change sits five times below the noise already disclosed in the methods, and buys
# back half the compute. Arms finished before this line changed (biocarta, c1_positional,
# s25_paper_geneonly) ran at 50; the methods section states this.
$LR = 1e-4; $EPOCHS = 100; $PATIENCE = 20; $DR = 0.5; $HEADS = 4

# Training writes checkpoints and a summary, and nothing else. Per-patient predictions,
# per-fold metric reports and the gene -> pathway -> prototype attention chain all come from a
# separate `evaluate` pass. Without it there are no per-patient risk scores, so no patient-level
# bootstrap is possible, and the interpretability chain the architecture is built around has no
# result at all. That pass is a few minutes of GPU against saved checkpoints, but it has to be
# re-run per arm, so every arm that finishes without it adds to the backlog. It now runs
# automatically and DONE means trained AND evaluated.
#
# $SAVE_ATTN controls the attention export. Training sets save_attention_weights=false to keep
# epochs fast, so evaluate runs against a copy of the run's config with the flag flipped.
$SAVE_ATTN = $true

# proc = processed dir holding gene_expression.csv + bipartite_graph.pt
# pkl  = vocabulary to build that graph from; $null means the graph already exists
$ARMS = @(
  # Reordered: the Reactome comparator is promoted to run straight after C1, because
  # "swap Reactome for BioCarta" is the question, and BioCarta's 0.6565 has no valid
  # control until Reactome exists at this same configuration. The controls that follow
  # tell us WHY any difference arises; Reactome tells us whether there is one at all.
  @{ tag="biocarta";     proc="$T/results_fusion_biocarta"; pkl="$T/assets/pathways_venv/biocarta/pathways_base_biocarta_g3-200_j100.pkl";           gene=$true }
  @{ tag="c1_positional";proc="$T/results_fusion_c1";       pkl="$T/assets/pathways_venv/c1_positional/pathways_base_c1_positional_g3-200_j100.pkl"; gene=$true }
  @{ tag="reactome";     proc="$T/results_reactome";        pkl=$null; gene=$true }
  @{ tag="random_sets";  proc="$T/results_fusion_random";   pkl="$T/assets/pathways_venv/random_sets/pathways_base_random_s1234_g3-200_j100.pkl";    gene=$true }
  @{ tag="kegg_medicus"; proc="$T/results_kegg_medicus";    pkl=$null; gene=$true }
  @{ tag="kegg_legacy";  proc="$T/results_kegg_legacy";     pkl=$null; gene=$true }
  @{ tag="wsi_only";     proc="$T/results_reactome";        pkl=$null; gene=$false }
)

foreach ($a in $ARMS) {
  $tag = $a.tag; $proc = $a.proc; $dir = "$OUT/$tag"
  # A marker is only honoured if a result sits beside it. See the note where DONE is written.
  if (Test-Path "$dir/DONE") {
    if (Get-ChildItem $dir -Recurse -Filter summary.json -EA SilentlyContinue | Select-Object -First 1) {
      Write-Host "  skip $tag (done)" -ForegroundColor DarkGray; continue
    }
    Write-Host "  $tag has a DONE marker but no summary.json - stale, re-running" -ForegroundColor Yellow
    Remove-Item "$dir/DONE" -Force -EA SilentlyContinue
  }
  Write-Host "`n=========== $tag ===========" -ForegroundColor Cyan

  if ($a.pkl) {
    Write-Host ">>> preprocess genes" -ForegroundColor Yellow
    $cfg = "configs/preprocessing/preprocess_genes_$tag.yaml"
    (Get-Content "configs/preprocessing/preprocess_genes.yaml") | ForEach-Object {
        if ($_ -match '^\s*output_dir:')        { "  output_dir: $proc" }
        elseif ($_ -match '^\s*reactome_base:') { "  reactome_base: $($a.pkl)" }
        else { $_ }
      } | Set-Content $cfg -Encoding utf8
    & $V main.py preprocess genes --config $cfg 2>&1
    if ($LASTEXITCODE -ne 0) { Write-Host "  ### preprocess FAILED for $tag - skipping ###" -ForegroundColor Red; continue }
  }

  $bg = "$proc/processed/TCGA-BLCA/bipartite_graph.pt"
  if (-not (Test-Path $bg)) { Write-Host "  ### no bipartite graph at $bg - skipping ###" -ForegroundColor Red; continue }

  # gene-only arms never read the WSI tensors; skipping the per-access disk read is a ~10x
  # speedup and provably does not change N or fold membership.
  if (-not $a.gene) { Remove-Item Env:\PP_SKIP_WSI -EA SilentlyContinue }

  Write-Host ">>> train  (lr=$LR epochs=$EPOCHS dropout=$DR heads=$HEADS gene=$($a.gene))" -ForegroundColor Yellow
  Remove-Item -Recurse -Force $dir -EA SilentlyContinue
  & $V main.py train --config configs/experiments/experiment.yaml `
      dataset=TCGA-BLCA `
      paths.output_dir="$proc" `
      output.experiments_dir="$dir" `
      input.gene_expression="$proc/processed/TCGA-BLCA/gene_expression.csv" `
      input.bipartite_graph="$bg" `
      input.wsi_features_dir="$WSI_DIR" `
      input.labels="$LAB/labels.csv" `
      input.splits="$LAB/data_splits.pkl" `
      model.branches.gene=$($a.gene.ToString().ToLower()) `
      model.branches.wsi=true `
      model.gene_encoder.dropout=$DR model.gene_encoder.num_heads=$HEADS `
      model.fusion.dropout=$DR model.fusion.num_heads=$HEADS `
      training.learning_rate=$LR training.weight_decay=1e-5 `
      training.max_epochs=$EPOCHS training.patience=$PATIENCE `
      visualization.save_attention_weights=false `
      experiment.seed=42 2>&1

  if ($LASTEXITCODE -eq 0) {
    Write-Host ">>> evaluate (predictions, per-fold metrics, attention=$SAVE_ATTN)" -ForegroundColor Yellow
    $ck = (Get-ChildItem $dir -Directory -EA SilentlyContinue | Select-Object -First 1)
    if ($ck) {
      $ecfg = Join-Path $ck.FullName "config_eval.yaml"
      $flag = if ($SAVE_ATTN) { '  save_attention_weights: true' } else { '  save_attention_weights: false' }
      (Get-Content (Join-Path $ck.FullName "config.yaml")) -replace '^\s*save_attention_weights:\s*\w+\s*$', $flag |
        Set-Content $ecfg -Encoding utf8
      & $V main.py evaluate --checkpoint-dir $ck.FullName --config $ecfg 2>&1
      if ($LASTEXITCODE -ne 0) { Write-Host "  ### evaluate FAILED for $tag (checkpoints are intact, re-run evaluate alone) ###" -ForegroundColor Red }
      else {
        $ev = Join-Path $ck.FullName "evaluation"
        if (Test-Path $ev) {
          $mb = (Get-ChildItem $ev -Recurse -File | Measure-Object Length -Sum).Sum / 1MB
          Write-Host ("  evaluation outputs: {0:N1} MB" -f $mb) -ForegroundColor DarkGray
        }
      }
    } else { Write-Host "  ### no run dir under $dir, skipping evaluate ###" -ForegroundColor Red }

    # DONE is a claim that this arm produced a usable result, and the loop trusts it forever
    # after: an arm carrying the marker is skipped without inspection. Writing it on exit code
    # alone is not safe, because a run can exit zero having produced nothing, and the marker
    # then hides a missing arm indefinitely. kegg_legacy was skipped for over an hour on a
    # marker sitting next to an empty directory. Require the summary before making the claim.
    $sj = Get-ChildItem $dir -Recurse -Filter summary.json -EA SilentlyContinue | Select-Object -First 1
    if ($sj) {
      New-Item -ItemType File -Force -Path "$dir/DONE" | Out-Null
      Write-Host ("  {0}: mean C-index {1:N4}" -f $tag, ((Get-Content $sj.FullName -Raw | ConvertFrom-Json).mean_c_index)) -ForegroundColor Green
    } else {
      Write-Host "  ### $tag exited 0 but wrote no summary.json - NOT marking DONE, it will be retried ###" -ForegroundColor Red
    }
  } else { Write-Host "  ### train FAILED for $tag ###" -ForegroundColor Red }
}

Write-Host "`nAll arms at lr $LR / $EPOCHS epochs / dropout $DR / $HEADS heads." -ForegroundColor Green
Write-Host "Reference: gene-only at this config = 0.6007 (paper 0.604); at lr 1e-5 = 0.5473." -ForegroundColor Green
