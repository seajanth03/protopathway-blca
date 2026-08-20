# ProtoPathway TCGA: BLCA replication, then Reactome to KEGG swap

Goal, per supervisor: (1) reproduce the ProtoPathway cancer survival results on TCGA so you are
certain the pipeline runs correctly, starting with one cohort (TCGA-BLCA), then (2) swap the pathway
annotation source from Reactome+Hallmark to KEGG and test whether the C-index improves. Reactome
stays as the baseline.

This document is the runbook. The companion script `build_kegg_pathways.py` builds the KEGG graph.

---

## 0. The key technical finding (why this is tractable)

ProtoPathway's gene branch is a bipartite graph neural net over a gene-pathway graph. The graph is
built in two stages and the pathway source only enters at stage 1:

```
Stage 1  main.py preprocess pathways  -> pathways_base_<params>.pkl   (source-level, run once)
Stage 2  main.py preprocess genes     -> bipartite_graph.pt           (per cohort)
Stage 3  main.py preprocess splits     -> data_splits.pkl
Train    main.py train ...             -> checkpoints + C-index
```

I read the actual source. `preprocessing/preprocess_genes.py` consumes only these columns of the
stage-1 `pathways_df`: `pathway_id, pathway_name, genes, gene_count, source`. It never uses
Reactome's `depth` or `category`. The model (`models/protopath.py`) consumes only
`bipartite_graph.pt` and is agnostic to the pathway source.

Consequence: swapping Reactome to KEGG needs **no model or graph-code changes**. You produce a
`pathways_base_kegg_*.pkl` in the same schema and repoint one config field
(`preprocess_genes.yaml: input.reactome_base`). The README confirms this is intended ("alternative
pathway sources"). That is exactly what `build_kegg_pathways.py` does, and it is already validated
to emit the correct schema.

---

## 1. What to download (everything except WSI features is on Hugging Face)

Two gated repos. Both auto-reject personal email. **Use your university email** as the *primary*
email on your Hugging Face account or both downloads are denied. Your account here is a gmail
address; fix this first, it is the critical path.

1. `AmayaGS/ProtoPathway` (model assets): preprocessed BLCA cohort, trained checkpoints, the
   Reactome pathway graph, and raw inputs for re-preprocessing.
2. `MahmoodLab/UNI2-h-features` (the embeddings your supervisor mentioned): precomputed UNI2-h
   patch features for TCGA slides, `.h5` per slide, `1 x N x 1536`, 256px @ 20x. This removes the
   single most expensive step (extracting features from gigapixel slides).

```bash
huggingface-cli login   # paste a token from an account whose primary email is institutional

# ProtoPathway BLCA cohort + pathway graph + raw inputs (for the KEGG rebuild)
huggingface-cli download AmayaGS/ProtoPathway \
    --include "cohorts/TCGA-BLCA/*" "pathways/pathways_base_*" \
              "raw_inputs/Reactome/*" "raw_inputs/Hallmark/*" "raw_inputs/TCGA-BLCA/*" \
    --local-dir ./assets

# Mahmood UNI2-h features for BLCA (per-slide .h5)
huggingface-cli download MahmoodLab/UNI2-h-features TCGA/TCGA-BLCA.tar.gz \
    --repo-type dataset --local-dir ./wsi_raw
tar -xzf ./wsi_raw/TCGA/TCGA-BLCA.tar.gz -C ./wsi_raw/
```

`cohorts/TCGA-BLCA/` gives you `gene_expression.csv`, `bipartite_graph.pt`, `labels.csv`,
`data_splits.pkl`, and `checkpoints/best_fold_{0..4}.pt`.

---

## 2. Environment (Windows)

Repo requires Python 3.11.7, PyTorch 2.5.1, PyG 2.6, and lists CUDA 12.4. Note on compute: the
model is tiny (480K params, 13.6 ms/patient) and the expensive feature extraction is already done,
so even **CPU works** for one cohort, just slower. If you have an NVIDIA GPU use the cu124 wheels;
if not, install CPU torch and pass `--device cpu` to `train`.

```powershell
git clone https://github.com/AmayaGS/ProtoPathway
cd ProtoPathway
python -m venv protopath
.\protopath\Scripts\activate

# GPU:
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
# CPU only (no NVIDIA GPU): pip install torch==2.5.1 torchvision==0.20.1
pip install -r requirements.txt
```

PyG (`torch_geometric==2.6.0`) is in requirements; if its wheels complain, install from the PyG
index matching your torch/CUDA build.

---

## 3. Replicate BLCA (prove the pipeline before changing anything)

Do this in two steps, cheap then full.

**3a. Evaluate the published checkpoints (no training).** Confirms you can load the model, the
graph, and the WSI features and reproduce the paper's number directly.

- Point `configs/experiments/experiment.yaml` `paths` and `input` blocks at your local
  `./assets/cohorts/TCGA-BLCA/` (gene_expression, bipartite_graph, labels, splits) and at the
  UNI2-h features dir.
- WSI features integration: the config expects per-patient `.pt` files under
  `processed/TCGA-BLCA/wsi_features_per_patient`. The Mahmood download is per-slide `.h5`. The
  `main.py preprocess wsi` step (`configs/preprocessing/preprocess_wsi.yaml`) maps slides to
  patients and writes the per-patient `.pt`. **Verify this step first** with a couple of patients,
  it is the most likely integration snag (slide-to-case ID mapping via the TCGA barcode, and the
  `.h5` key names).

```powershell
python main.py evaluate --checkpoint-dir .\assets\cohorts\TCGA-BLCA\checkpoints
```

Match the per-fold and pooled C-index against the paper's BLCA cell in the main results table.
Reported overall is 0.670 across the five cohorts (BRCA, BLCA, COADREAD, HNSC, STAD; N=2,010),
ahead of MCAT 0.662, SurvPath 0.660, MMP 0.659. Read the per-cohort BLCA value from the paper and
treat reproducing it (within fold variance) as the green light.

**3b. Retrain BLCA from scratch.** Confirms end-to-end reproducibility, not just checkpoint loading.

```powershell
python main.py train --config configs\experiments\experiment.yaml dataset=TCGA-BLCA
python main.py evaluate --checkpoint-dir results\TCGA-BLCA\<experiment_name>
```

Expect run-to-run variation across folds; the mean C-index should land near 3a. If it does, the
pipeline is correct and you move to the swap.

---

## 4. The KEGG swap (the actual experiment)

Keep everything fixed except the pathway source: same cohort, same WSI features, **same CV splits**,
same hyperparameters. Only `bipartite_graph.pt` changes, because only the pathway base changed. That
is a clean, single-variable ablation.

**4a. Get a KEGG gene-symbol GMT.** Use HGNC symbols so the gene space matches TCGA expression and
the Reactome baseline. From MSigDB (https://www.gsea-msigdb.org/gsea/msigdb), collection C2:CP:KEGG:

- `c2.cp.kegg_medicus.v*.Hs.symbols.gmt`  (current KEGG, ~600 sets, closest in count to Reactome's
  662, use this for the main comparison)
- `c2.cp.kegg_legacy.v*.Hs.symbols.gmt`  (the classic ~186 KEGG sets, run as a sensitivity check)

Equivalent via R if you prefer your supervisor's clusterProfiler route:
`msigdbr(species="Homo sapiens", category="C2", subcategory="CP:KEGG_MEDICUS")`, then write a GMT
of symbols. Avoid clusterProfiler's native `enrichKEGG`/KEGG.db path here, it returns Entrez IDs and
would force an extra symbol mapping that the MSigDB symbol GMT sidesteps.

**4b. Build the KEGG pathway base** (run from inside the repo so `utils/` is importable):

```powershell
python build_kegg_pathways.py `
    --gmt path\to\c2.cp.kegg_medicus.v2024.1.Hs.symbols.gmt `
    --out-dir .\assets\pathways `
    --min-genes 3 --max-genes 200 --jaccard 1.0
```

Size bounds (3-200) and redundancy (Jaccard 1.0) match the Reactome baseline config for a fair
comparison. Output: `assets\pathways\pathways_base_kegg_g3-200_j100.pkl`.

**4c. Rebuild the cohort graph on KEGG and retrain.** Edit
`configs/preprocessing/preprocess_genes.yaml`:

```yaml
input:
  reactome_base: ./assets/pathways/pathways_base_kegg_g3-200_j100.pkl   # was the Reactome pkl
```

Write KEGG outputs to a separate dir (e.g. `processed/TCGA-BLCA_kegg/`) so you do not clobber the
Reactome run, then:

```powershell
python main.py preprocess genes  --config configs\preprocessing\preprocess_genes.yaml dataset=TCGA-BLCA
python main.py preprocess splits --config configs\preprocessing\create_splits.yaml    dataset=TCGA-BLCA
python main.py train    --config configs\experiments\experiment.yaml dataset=TCGA-BLCA
python main.py evaluate --checkpoint-dir results\TCGA-BLCA\<kegg_experiment_name>
```

Reuse the **same** `data_splits.pkl` as the Reactome run so folds are identical. Only regenerate
splits if patient membership changed (it should not; the swap only changes gene-pathway edges).

---

## 5. What to report

Per fold and pooled, Reactome baseline vs KEGG, on identical splits:

- C-index: mean and std across the 5 folds, both pathway sources.
- Graph scale: number of pathways, genes, edges (from `preprocessing_info.json`), so a C-index
  change can be read against how much the graph changed.
- A paired comparison across folds (e.g. paired test or just per-fold deltas) since folds are
  matched. The repo ships `utils/analysis/` with cross-fold pooling and rank-based statistics; reuse
  it rather than rolling your own.

Then extend: repeat 4 with `kegg_legacy` as a sensitivity check, and once BLCA is solid, scale the
same procedure to the other four cohorts.

---

## 6. Honest caveats and risks

- **Gated access is the real blocker.** Nothing runs until the institutional-email Hugging Face
  access clears for both repos. Start it today.
- **WSI feature mapping** (slide `.h5` to per-patient `.pt`) is the most likely place to lose a day.
  Validate the `preprocess wsi` step on 2-3 patients before trusting the full cohort.
- **Fair comparison discipline.** The whole claim rests on changing only the pathway source. Same
  WSI features, same splits, same hyperparameters, same size/redundancy filters. Do not retune the
  model for KEGG, or you cannot attribute a C-index change to the annotation source.
- **No guarantee KEGG wins.** KEGG is smaller and more metabolic, Reactome+Hallmark is broader. KEGG
  may help, hurt, or wash out. A clean null result (KEGG no better) is still a publishable finding
  for "does the pathway ontology matter for ProtoPathway." Frame it that way to the supervisor.
- **Gene identifier drift.** A few KEGG symbols may not match TCGA expression symbols; the coverage
  filter handles it, but check `preprocessing_info.json` for how many genes/pathways survived versus
  the Reactome run, large attrition would distort the comparison.
- **Beyond KEGG.** GO (BP/MF/CC) and cell-type deconvolution sets plug into the exact same script
  (any symbol GMT). GO-BP will produce a much larger, more granular graph, worth a later arm once
  KEGG is done.

---

## Sources

- Paper: ProtoPathway: Biologically Structured Prototype-Pathway Fusion for Multimodal Cancer
  Survival Prediction, arXiv:2605.21454.
- Code: https://github.com/AmayaGS/ProtoPathway  (assets on https://huggingface.co/AmayaGS/ProtoPathway)
- WSI features: https://huggingface.co/datasets/MahmoodLab/UNI2-h-features
- Pathway sets: MSigDB C2:CP:KEGG (https://www.gsea-msigdb.org/gsea/msigdb), Reactome
  (https://reactome.org).
