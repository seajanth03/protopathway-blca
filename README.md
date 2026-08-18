# ProtoPathway in TCGA bladder cancer

Code, derived data and results for an MSc Bioinformatics dissertation asking a narrow
question about multimodal survival models: **does the biologically structured pathway
component contribute anything beyond arbitrary grouping and dimensionality reduction of the
same size?**

Author: Seajanth
Cohort: TCGA-BLCA, 359 patients with matched whole-slide images, bulk RNA-seq and follow-up
Base model: ProtoPathway (Gallagher-Syed et al., 2026, arXiv:2605.21454)

---

## What the study found

Published branch ablations show a multimodal model beating either unimodal model. That
establishes the gene branch contributes something. It does not establish that the *biology*
in the pathway grouping is what contributes, because a gene-to-pathway graph reduces
dimension and imposes a grouping at the same time, and removing the branch removes both.

Holding the architecture fixed and substituting only the pathway definitions gives:

**Does the model beat the clinical variables shipped with the cohort?**
Age alone reaches 0.6181. No arm has a clear advantage over it on these folds.

**How much does the genomic branch add?**
Between +0.0076 and +0.0189 in mean concordance depending on vocabulary, and every
confidence interval includes zero.

**Does the choice of pathway vocabulary matter?**
The six model means fall within 0.0112, and the positional and random controls rank
highest.

**Do curated pathways beat matched controls?**
Not detectably. Raising pathway effective rank from about 1 to about 22 left the
curated-versus-random difference at +0.0027 (p = 0.63, MDE 0.0194).

**Can the pathway attention be read as biology?**
Not on this evidence. Gates were close to uniform and pathway rankings differed across
folds.

**How much resolution do five folds give?**
The entire 0.0112 spread across vocabularies is smaller than the movement produced by
changing the seed.

Two reproducibility problems surfaced on the way. The repository applies a global learning
rate of 1e-5 while the paper specifies 1e-4 for BLCA, and although 1e-4 appears in
per-encoder fields and output-directory names the optimiser never reads them; retraining
genomics-only at the published rate moved concordance from 0.5473 to 0.6007 against a
published 0.604. And the shipped cross-validation splits contain no test set, so every
checkpoint, including the published one, is selected on the fold it is then scored on. Both
are documented in `analysis/next_experiments/PATCHES.md` and in the dissertation.

---

## Layout

```
model/                ProtoPathway source as used, unmodified except where PATCHES.md says
analysis/
  next_experiments/   every analysis in the dissertation, one script per question,
                      plus PATCHES.md: repository defects hit during the work
  kegg_experiment/    the earlier KEGG vocabulary comparison, kept as a run record
  pipeline_scripts/   segmentation, tiling and feature extraction
  *.py                pathway-graph builders and the random-grouping controls
  RUNBOOK.md          end-to-end run order
results/
  results_master.json per-fold numbers for the superseded 1e-5 arms, kept because the
                      learning-rate comparison in the dissertation is built from them
  cv_metrics/         per-fold metrics for the corrected-configuration arms
  build_results.py    regenerates the superseded tables T1 to T7 and figures F1 to F5;
                      read results/README.md before citing anything it produces
  tables/             T0 and T8 to T34 as CSV; numbering has gaps where a table was
                      superseded or folded into another
  figures/            F6 to F16 and FA to FD as PNG and vector PDF
data/
  raw_inputs/         clinical file and the 4,999-gene expression matrix
  processed/          labels, folds, gene-expression matrix, gene-to-pathway graph
  pathway_graphs/     the derived gene-to-pathway mapping under each vocabulary
  README.md           what is deliberately not here and how to obtain it
dissertation/         the written work and its figures
tools/                the script that applied supervisor feedback to the dissertation
```

## Reproducing

```bash
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cd results

# current figures, from the shipped tables and saved embeddings, no GPU needed
python build_question_figures.py        # F7, F9, F11
python build_manuscript_figures.py      # FA, FB, FC
python build_diagnostic_figures.py      # F8; F15 and F16 also need run outputs not shipped here

# dissertation Figures 12 and 13, from the saved embeddings rather than the model
python redraw_F6_embedding_maps.py

# the baseline cohort table; downloads four public files on first run and caches them
python ../analysis/next_experiments/cohort_characteristics.py --out tables
```

`build_results.py --no-discover` regenerates T1 to T7 and F1 to F5 from
`results_master.json`. Those describe the arms trained at the released learning rate of
1e-5, which the dissertation treats as superseded and uses only for the learning-rate
comparison, so run it knowingly; `results/README.md` has the details.

Retraining any arm needs the whole-slide patch features, which are not in this repository
(see `data/README.md`) and a GPU. Runs took four to six hours per arm. The PowerShell
launchers and preprocessing configs under `analysis/` keep the absolute paths of the
machine the experiments ran on; they are records of the exact invocations, not portable
scripts.

## What the numbers here can and cannot support

The cross-validation splits have training and validation partitions and no test set, and
each checkpoint is early-stopped on the fold it is then scored on. Absolute concordances in
this repository and in the paper it replicates are therefore optimistically biased. Only
comparisons made within the same protocol, on the same folds, are interpretable. The five
folds are also disjoint in tissue source site, so fold identity is recoverable from either
branch's embedding at close to 100 % and site cannot be used as a predictor at all.

## Licence

Code in this repository is MIT licensed (see `LICENSE`). The data files under `data/` are
derived from TCGA, which is open access, and remain subject to the NIH Genomic Data Sharing
Policy. Pathway definition files from MSigDB and KEGG are **not** redistributed here; see
`data/README.md` for how to obtain them under their own terms.
