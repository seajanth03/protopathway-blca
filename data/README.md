# Data

Everything here is either open-access TCGA data or derived from it. Two categories are
deliberately absent.

## Not included: too large

- Whole-slide images (`.svs`), hundreds of GB. From the GDC Data Portal, TCGA-BLCA
  diagnostic slides.
- UNI2-h patch features, one `.h5` per slide, about 28 GB. Precomputed and distributed
  by MahmoodLab for TCGA.
- Per-patient pooled feature tensors (`.pt`), about 100 GB. Produced by
  `model/preprocessing/preprocess_wsi.py`.
- Training checkpoints and attention weight dumps, about 5 GB. Produced by training.

Retraining requires the patch features. `analysis/RUNBOOK.md` gives the order.

## Not included: licensing

Pathway definition files are not redistributed:

- **MSigDB** gene set files (`h.all`, `c1` to `c8`, and the KEGG legacy and MEDICUS subsets)
  are distributed by the Broad Institute under terms that require registration and, for the
  KEGG-derived subsets, carry a Kanehisa Laboratories copyright with CC BY-SA 4.0 terms.
  Download them yourself from https://www.gsea-msigdb.org/gsea/msigdb and place the `.gmt`
  files in `analysis/gmt/`.
- **Reactome** is freely available (CC0) from https://reactome.org/download-data and is
  fetched by `analysis/build_pathways.py`.

What *is* included is the **derived** gene-to-pathway mapping under each vocabulary, in
`pathway_graphs/<vocabulary>/pathways.csv`, together with the config that produced it. Those
are the actual model inputs, so the fusion results can be inspected without the source `.gmt`
files, and they are small.

## Included

```
raw_inputs/
  TCGA-BLCA.csv           423 rows: case_id, slide_id, age, tissue source site, three
                          survival endpoints with their censoring flags, sex, oncotree code.
                          Distributed with the modelling code. Note what is NOT in it:
                          stage and grade, which is why cohort_characteristics.py fetches
                          them from cBioPortal and UCSC Xena.
  rna_clean.csv           360 x 4,999, log2-scaled, rows are patients. The filtered matrix
                          the model actually consumes, not the full transcriptome. One row
                          (TCGA-C4-A0F6) is absent from the splits, so 359 reach any model.

processed/
  labels.csv              case_id, survival_time, event, survival_bin (four quantile bins)
  data_splits.pkl         the five predefined SurvPath folds, Train and Val only, no test
  gene_expression.csv     360 x 4,574 for the Reactome arm; read with index_col=0.
                          Same 360 rows as rna_clean.csv; the splits select 359
  bipartite_graph.pt      the gene-to-pathway graph the encoder is built on
  wsi_patient_ids.csv     which patients have usable slide features
  *_config.yaml           the exact preprocessing configs used

pathway_graphs/
  reactome/               the reference vocabulary, Reactome plus MSigDB Hallmark
  kegg_legacy/            KEGG legacy gene sets
  kegg_medicus/           KEGG MEDICUS
  fusion_biocarta/        BioCarta
  fusion_c1/              MSigDB C1, positional gene sets, a negative control
  fusion_random/          size-matched random groupings, the control that matters
```

## Provenance of the added clinical variables

`analysis/next_experiments/cohort_characteristics.py` builds the baseline cohort table. It
downloads and caches:

- cBioPortal `blca_tcga_pan_can_atlas_2018` patient clinical data: stage, T/N/M, race,
  neoadjuvant therapy
- UCSC Xena `TCGA.BLCA.sampleMap/BLCA_clinicalMatrix`: histologic grade
- UCSC Xena `TCGA.BLCA.sampleMap/HiSeqV2`: log2(normalised count + 1) expression, used only
  for consensus subtype calling
- consensusMIBC v1.1.0 centroids (Kamoun et al., 2020) from the cit-bioinfo repository

Molecular class is the published nearest-centroid call, not a signature-score approximation.
Event counts are recomputed from `processed/labels.csv` rather than taken from the external
sources, so the cohort table cannot disagree with the endpoint table in the dissertation.
