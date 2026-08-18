# ProtoPathway TCGA: replication, then the Reactome to KEGG swap (BLCA first)

Plan, agreed: reproduce the published ProtoPathway result on **TCGA-BLCA**
with the original **Reactome+Hallmark** pathway graph as the baseline, then swap
the genomic branch to **KEGG** and compare C-index on the same splits/seeds.
Keep Reactome as the reference, KEGG as the experimental arm. Expand to the other
four cohorts only after BLCA round-trips cleanly.

---

## 0. What "changing the pathway database" actually means

ProtoPathway's genomic branch is a **bipartite graph neural net over a
gene-to-pathway graph** (paper: 662 pathways, 4,574 genes, 17,275 edges, from
Reactome + MSigDB Hallmark). The graph is built in two stages:

```
Stage 1  main.py preprocess pathways  -> pathways_base_<params>.pkl   (source-level, run once)
Stage 2  main.py preprocess genes     -> bipartite_graph.pt           (per cohort)
```

I read the actual repo code. The Stage-2 builder (`preprocessing/preprocess_genes.py`)
consumes only these columns of `pathways_df` from the Stage-1 pickle:

```
pathway_id, pathway_name, genes (list[str]), gene_count, source
```

It never uses Reactome's `depth` or `category` (those only drive Stage-1
filtering). The model (`models/protopath.py`) consumes only `bipartite_graph.pt`
and is agnostic to where pathways came from. **Conclusion: switching Reactome to KEGG
needs no model or graph-code changes.** You produce a KEGG `pathways_base_*.pkl`
with that schema and repoint one config field. That is exactly what
`build_kegg_pathways.py` (in this folder) does, and the README's "alternative
pathway sources" line confirms this is the intended extension point.

---

## 1. Two blockers to clear first

**Gated HuggingFace access: use your QMUL/institutional email, not Gmail.**
Both datasets you need are gated and auto-reject @gmail/@hotmail/@qq accounts:
- `AmayaGS/ProtoPathway`: preprocessed cohorts, checkpoints, Reactome graph, raw inputs.
- `MahmoodLab/UNI2-h-features`: the precomputed TCGA slide features (the part the
  ProtoPathway repo does NOT redistribute).

Set your HF account's **primary email** to your university address, request access
to both, then `huggingface-cli login` with a token. Do this today; approval is the
critical path.

**Compute.** The model is tiny (480K params, 13.6 ms/patient) and the expensive
step, slide feature extraction, is already done (you download UNI2-h features).
So a single NVIDIA GPU is comfortable, and even CPU training on one cohort is
viable (`main.py train --device cpu`). Training for this study ran locally.
Without a CUDA GPU, pass `--device cpu` to the train command.

---

## 2. Environment (Windows)

```bat
git clone https://github.com/AmayaGS/ProtoPathway
cd ProtoPathway
python -m venv protopath
protopath\Scripts\activate

:: GPU box (CUDA 12.4):
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
:: CPU-only box instead:
:: pip install torch==2.5.1 torchvision==0.20.1

pip install -r requirements.txt
```

requirements already include networkx, torch_geometric, scikit-survival, etc.

---

## 3. Download BLCA assets

```python
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id="AmayaGS/ProtoPathway",
    local_dir="./assets",
    allow_patterns=["cohorts/TCGA-BLCA/*", "pathways/pathways_base_*",
                    "raw_inputs/Reactome/*", "raw_inputs/Hallmark/*",
                    "raw_inputs/TCGA-BLCA/*"],
)
```

This gives you: the preprocessed BLCA cohort (`gene_expression.csv`,
`bipartite_graph.pt`, `labels.csv`, `data_splits.pkl`, `checkpoints/best_fold_{0..4}.pt`),
the Reactome graph, and the raw inputs (you need these later to rebuild for KEGG).

### UNI2-h slide features (separate, gated dataset)

```bat
huggingface-cli download MahmoodLab/UNI2-h-features TCGA/TCGA-BLCA.tar.gz ^
    --repo-type dataset --local-dir .\uni2h_features
```

Each archive is per-slide `.h5` (features `1 x num_patches x 1536`, 256px @ 20x).
ProtoPathway expects **per-patient `.pt`** files under
`processed/TCGA-BLCA/wsi_features_per_patient/`, referenced by the manifest in
`configs/data.yaml` / `preprocess_wsi.yaml`. The `main.py preprocess wsi` step does
this slide-to-patient mapping; point its config at the unpacked `.h5` directory and
the BLCA case manifest. **This is the one integration seam to watch**: confirm the
slide barcodes in the `.h5` filenames map to the `case_id`s in `labels.csv`
(TCGA barcode `TCGA-XX-XXXX`). Multiple slides per patient get pooled.

---

## 4. Reproduce the Reactome baseline (confirm ProtoPathway works)

Point `configs/experiments/experiment.yaml` `paths`/`input` blocks at your
`./assets/cohorts/TCGA-BLCA/`, `./assets/pathways/`, and the
`wsi_features_per_patient` dir. Then **evaluate the published checkpoints first**;
this proves the setup before you spend any training time:

```bat
python main.py evaluate --checkpoint-dir .\assets\cohorts\TCGA-BLCA\checkpoints
```

This loads all 5 folds and reports C-index. Sanity target: the paper's headline is
0.670 averaged across the five cohorts (ProtoPathway > MCAT 0.662 > SurvPath 0.660
> MMP 0.659); BLCA's own value will differ from the mean, so treat the shipped
checkpoint's reported C-index as the number to match. If your eval reproduces it,
the WSI-feature mapping and configs are correct.

Then confirm you can **retrain** and land in the same ballpark:

```bat
python main.py train --config configs\experiments\experiment.yaml dataset=TCGA-BLCA
python main.py evaluate --checkpoint-dir results\TCGA-BLCA\<experiment_name>
```

Use `experiment.seed` and the shipped `data_splits.pkl` so folds match. Expect
small variance vs the checkpoint; if you're within ~1 SE per fold, replication holds.

---

## 5. Swap to KEGG

**Get a KEGG gene-set GMT in gene SYMBOLS** (so the identifier space matches the
TCGA expression matrix and the Reactome baseline). From MSigDB:
- `c2.cp.kegg_medicus.v2024.1.Hs.symbols.gmt`: current KEGG, ~600 sets (closest in
  count to Reactome's 662; **use this for the main comparison**).
- `c2.cp.kegg_legacy.v2024.1.Hs.symbols.gmt`: classic ~186 KEGG sets (run as a
  sensitivity check).

If you prefer the clusterProfiler/R route your supervisor mentioned, generate the
GMT with `msigdbr(species="Homo sapiens", category="C2", subcategory="CP:KEGG_MEDICUS")`
and write it out in symbol form. Avoid clusterProfiler's native `enrichKEGG`
identifiers (Entrez) unless you map them back to symbols first.

**Build the KEGG pathway base** (script in this folder, already tested):

```bat
python build_kegg_pathways.py ^
    --gmt path\to\c2.cp.kegg_medicus.v2024.1.Hs.symbols.gmt ^
    --out-dir .\assets\pathways ^
    --min-genes 3 --max-genes 200 --jaccard 1.0
```

Same size bounds (3 to 200) and redundancy threshold (1.0) as the Reactome baseline,
for a fair comparison. Output: `pathways_base_kegg_g3-200_j100.pkl` in the repo's
exact schema.

**Repoint one field** in `configs/preprocessing/preprocess_genes.yaml`:

```yaml
input:
  reactome_base: ./assets/pathways/pathways_base_kegg_g3-200_j100.pkl
```

**Rebuild the cohort graph and retrain** (write to a separate output dir so you
don't overwrite the Reactome run):

```bat
python main.py preprocess genes  --config configs\preprocessing\preprocess_genes.yaml dataset=TCGA-BLCA
python main.py preprocess splits --config configs\preprocessing\create_splits.yaml     dataset=TCGA-BLCA
python main.py train    --config configs\experiments\experiment.yaml dataset=TCGA-BLCA experiment.name=blca_kegg
python main.py evaluate --checkpoint-dir results\TCGA-BLCA\blca_kegg
```

Reuse the **same `data_splits.pkl` and the same seed** as the Reactome run.
Patients are unchanged; only the gene-to-pathway graph differs. That isolates the
pathway-source effect.

---

## 6. Comparison protocol (so the result is defensible)

- Hold WSI features, expression matrix, CV splits, seed, and all hyperparameters
  fixed. The **only** thing that changes between arms is the pathway graph.
- Report **C-index mean ± SE across the 5 folds** for Reactome vs KEGG, per cohort.
- Because folds are paired (same split indices), use a **paired** test on the
  per-fold C-index deltas (or the repo's `utils/analysis` cross-fold pooling /
  rank-based stats) rather than treating arms as independent.
- Also log graph size for each arm (pathways, genes, edges) and pathway-set overlap
  (Jaccard of the gene universes); a C-index change is only interpretable
  alongside how much the annotation actually changed.
- Run both KEGG variants (MEDICUS and legacy) so a null result isn't just an
  artifact of KEGG being smaller than Reactome.

Decision rule: KEGG "improves" only if the paired per-fold delta is positive and
holds up beyond fold noise. A null or negative result is still a publishable
finding (Reactome's curation matters), so don't bury it.

---

## 7. Honest caveats

- **One cohort proves the loop, not the claim.** A pathway-source effect on BLCA
  alone could be cohort-specific. The headline needs all five cohorts.
- **Identifier mismatch is the most likely silent bug.** If KEGG symbols don't
  intersect the expression matrix well, the graph silently shrinks and C-index
  drops for the wrong reason. Check the Stage-2 log line "Genes (in pathways)" and
  the `gene_coverage.pdf` figure; KEGG coverage should be comparable to Reactome's,
  not collapsed.
- **GO is bigger and structurally different.** When you extend beyond KEGG, GO-BP
  has thousands of terms; you'll need stricter size/redundancy filtering or the
  graph explodes and the comparison stops being apples-to-apples.
- **Cell-type deconvolution sets** test a different biological axis (composition,
  not pathway activity); treat them as a separate experiment, not a drop-in.

---

## Files in this folder
- `build_kegg_pathways.py`: tested KEGG pathway-base builder (Reactome-schema output).
- `RUNBOOK.md`: this file.
