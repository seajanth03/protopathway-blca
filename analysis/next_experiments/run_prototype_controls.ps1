# run_prototype_controls.ps1 - does k-means prototype initialisation matter?
#
# THE GAP THIS FILLS
# The gene branch faced a control that demolished its premise: curated pathway resources did
# not outperform size-matched RANDOM gene sets, so the curation was not what produced the
# gain. The image branch -- the component that actually carries this model's performance --
# has never faced the equivalent test.
#
# What is known so far:
#   ProtoPathway image-only (K=16 k-means prototypes)   0.6329
#   mean pooling of the same UNI2-h features            0.6037   (+0.029, p=0.12)
#   mean+max pooling                                    0.6051
# So the prototype bank does appear to beat naive pooling, unlike pathways over random sets.
# But nothing yet separates "prototypes help" from "k-means initialisation helps".
#
# THE PROTOTYPES ARE LEARNABLE. wsi_encoder.py:53-58 makes self.proto an nn.Parameter, seeded
# from k-means centroids when they are supplied and from torch.randn otherwise. k-means
# therefore only sets a starting point; the model is free to move them. The question is
# whether that starting point matters at all.
#
# TWO CONTROLS, bracketing the question:
#   randproto   prototypes seeded from the MEAN OF RANDOM PATCH SUBSETS. Same scale, same
#               averaging as k-means, random membership. The exact transposition of the
#               random-gene-set control. Diagnostic on fold 0: k-means prototypes sit 0.99
#               apart on average, these 0.16 -- the spread is what the control removes.
#   randn       use_precomputed_centroids=false, so torch.randn. Weaker, because it differs
#               from k-means in scale as well as structure (std 0.38 vs 0.026), but it is a
#               one-flag change and bounds the other end.
#
# If randproto matches 0.633, k-means initialisation is not doing the work and the image
# branch's premise falls the same way the gene branch's did. If it drops toward mean pooling
# at 0.604, the initialisation is load-bearing and ProtoPathway's image branch survives a
# control that its gene branch does not -- a cleaner result than either component failing.
#
# Image-only arms at the paper's BLCA config, so they are comparable to arm 7 of
# run_all_paper_config.ps1. ~7 h each.
#
#   ..\tcga\next_experiments\run_prototype_controls.ps1 *>&1 | Tee-Object C:\Users\gonli\pp\sweep\proto_controls.log

$T   = "C:/Users/gonli/OneDrive/Documents/Claude/Projects/Image/Seajanth_Image/new_analysis_2026/tcga"
$V   = "C:/Users/gonli/OneDrive/Documents/Claude/Projects/Image/Seajanth_Image/new_analysis_2026/.venv/Scripts/python.exe"
$LAB = "$T/results/processed/TCGA-BLCA"
$WSI_DIR = "C:/Users/gonli/pp/wsi_features_per_patient"
$OUT = "C:/Users/gonli/pp/paper_config"

# wait for the vocabulary arms to finish with the GPU
$deadline = (Get-Date).AddHours(48)
while (-not (Test-Path "$OUT/wsi_only/DONE")) {
  if ((Get-Date) -gt $deadline) { Write-Host "vocabulary arms unfinished after 48 h - exiting" -ForegroundColor Red; exit 1 }
  Write-Host ("[{0}] waiting for run_all_paper_config to finish..." -f (Get-Date -Format 'MM-dd HH:mm')) -ForegroundColor DarkGray
  Start-Sleep -Seconds 600
}
Write-Host "`nGPU clear. Prototype controls." -ForegroundColor Cyan
powercfg /change standby-timeout-ac 0

$ARMS = @(
  @{ tag="randproto"; proc="$T/results_randproto";  precomputed="true"  }   # random-subset centroids on disk
  @{ tag="randn";     proc="$T/results_reactome";   precomputed="false" }   # torch.randn init
)

foreach ($a in $ARMS) {
  $dir = "$OUT/$($a.tag)"
  if (Test-Path "$dir/DONE") { Write-Host "  skip $($a.tag)" -ForegroundColor DarkGray; continue }
  Write-Host "`n=========== $($a.tag) ===========" -ForegroundColor Cyan
  Remove-Item -Recurse -Force $dir -EA SilentlyContinue
  & $V main.py train --config configs/experiments/experiment.yaml `
      dataset=TCGA-BLCA `
      paths.output_dir="$($a.proc)" `
      output.experiments_dir="$dir" `
      input.gene_expression="$($a.proc)/processed/TCGA-BLCA/gene_expression.csv" `
      input.bipartite_graph="$($a.proc)/processed/TCGA-BLCA/bipartite_graph.pt" `
      input.wsi_features_dir="$WSI_DIR" `
      input.labels="$LAB/labels.csv" `
      input.splits="$LAB/data_splits.pkl" `
      model.branches.gene=false model.branches.wsi=true `
      model.wsi_encoder.use_precomputed_centroids=$($a.precomputed) `
      model.gene_encoder.dropout=0.5 model.gene_encoder.num_heads=4 `
      model.fusion.dropout=0.5 model.fusion.num_heads=4 `
      training.learning_rate=1e-4 training.weight_decay=1e-5 `
      training.max_epochs=100 training.patience=20 `
      visualization.save_attention_weights=false `
      experiment.seed=42 2>&1
  if ($LASTEXITCODE -eq 0) {
    New-Item -ItemType File -Force -Path "$dir/DONE" | Out-Null
    $sj = Get-ChildItem $dir -Recurse -Filter summary.json -EA SilentlyContinue | Select-Object -First 1
    if ($sj) { Write-Host ("  {0}: mean C-index {1:N4}" -f $a.tag, ((Get-Content $sj.FullName -Raw|ConvertFrom-Json).mean_c_index)) -ForegroundColor Green }
  } else { Write-Host "  ### $($a.tag) FAILED ###" -ForegroundColor Red }
}

Write-Host "`nCompare: k-means prototypes (arm 7) vs randproto vs randn vs mean pooling 0.6037" -ForegroundColor Green
