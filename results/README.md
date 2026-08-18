# Results

Updated 2026-08-11.

## Status of the arms

Every arm is now trained at the configuration given in the source publication: learning rate
1e-4, 100 epochs, dropout 0.5, four attention heads, seed 42. Contrasts between them are
therefore measured at one schedule.

    Random gene sets       0.6611   control, no pathway biology
    C1 positional          0.6600   control, chromosomal address
    KEGG MEDICUS           0.6581
    BioCarta               0.6565
    Reactome + Hallmark    0.6554   the method's own reference vocabulary
    KEGG legacy            0.6499   sensitivity check on pathway count, 180 sets
    Image-only             0.6422   gene branch removed
    Genomics-only          0.6007   image branch removed

Six vocabularies, fifteen pairwise contrasts, largest difference 0.0112, smallest p 0.37.
Run directories are under `%PP_ROOT%/paper_config/`, one per arm, each with `summary.json`,
five checkpoints, `evaluation/` and a `source_snapshot/`.

## What is safe to cite, and what is not

`results_master.json` and everything in `_superseded/` describe arms trained at the released
learning rate of 1e-5. Their architecture facts (parameter counts, graph sizes) remain correct;
**their concordance values do not.** T1-T7 and F1-F5 derive from them.

**The representation analyses are now on corrected-configuration embeddings.**
`figures/F6_embeddings.npz` was re-extracted on 2026-08-12 from
`paper_config/reactome/..._dr_gene0.5_dr_fusion0.5..._20260810_055157`, verified by regressing the
npz's stored risk vector against that run's out-of-fold predictions, which agree to 0.0 over all
359 patients. The released-rate originals are archived under
`_superseded/released_config_embeddings_20260812/`.

Everything downstream of that file has been regenerated from it: **T8** (`make_umaps.py:273`, not
`batch_test.py`, which writes T11), **T9** (`dcor_analysis.py`), **T10** (`pdcor_test.py`),
**T11** (`batch_test.py`), **T12** and **T30** (`expression_signal_test.py`), **T33**
(`label_recovery.py`), and **F6**, **F7** and **FC**. The one qualification that survives is that
the corrected *genomics-only* branch has never been embedded separately, so these describe the
genomic representation inside the fused model, not a branch trained alone.

**T13 is not affected and does not need recomputation.** It was listed here as stale in error.
`cox_expression_baseline.py` reads `rna_clean.csv`, `labels.csv` and `data_splits.pkl` and loads
no checkpoint of any kind, so a ridge Cox on expression is independent of how ProtoPathway was
trained. Its five fold values stand whatever the learning rate was.

Everything else in `tables/` and `figures/` is current.

## Rebuilding

    python build_question_figures.py      # F7, F9, F11
    python build_diagnostic_figures.py    # F8; F15 and F16 need run outputs not shipped here
    python build_manuscript_figures.py    # FA, FB, FC
    python redraw_F6_embedding_maps.py    # F12, F13: the dissertation's Figures 12 and 13
    python ../analysis/next_experiments/cohort_characteristics.py --out tables   # T0, T0b, T0c

F15 and F16 were originally numbered F12 and F13; they were renamed so those numbers
belong only to the dissertation figures.

`build_results.py` regenerates T1-T7 and F1-F5 from `results_master.json`, which means it
regenerates superseded content. It is retained because the scripts above import its
palette, sizing and caption handling, and because the dissertation's learning-rate
comparison is built from the superseded arms. Run it only when that is what you want.

Analysis scripts that produce the current tables live in `../analysis/next_experiments/`.

## New tables, 2026-08-12

- T25 and T26: patient-level bootstrap, per arm and for all 28 arm pairs
  (`patient_bootstrap.py`)
- T30: the difference between the two partial distance correlations, tested
  (`expression_signal_test.py`)
- T31: blocked omnibus over the model-free panel, with the C1-excluded sensitivity
  (`resource_omnibus.py`)
- T32: resource-versus-control screens with Holm and BH, both control families
  (`resource_omnibus.py`)
- T33: label recovery from each representation (`label_recovery.py`)
- T34: attention diagnostics per arm (`attention_diagnostics.py`)

`build_manuscript_figures.py` produces FA, FB and FC, which previously had no generator.

## Known defects, fixed 2026-08-12

`dcor_analysis.py` reported the unbiased U-statistic dCor² but took its p-value from
`dcor.independence.distance_covariance_test`, a permutation test on the biased V-statistic
distance covariance. The two disagreed by up to 22x on identical statistics: image versus time
among events only was +0.03367 at p = 0.031 in T9 and p = 0.0014 in T12. Both tables now use one
estimator, `pdcor_test.dcor2u_perm_test`.

`paired()` in `build_results.py` and `../Manuscript/build_manuscript.py` now also emit
Nadeau-Bengio corrected quantities (`nb_*`) alongside the naive ones. At five folds the
correction multiplies the variance by 2.25, so every corrected interval is exactly 1.5x wider.

## Known defects, fixed 2026-08-11

`mde()` in `build_results.py` and `paired()` in `../Manuscript/build_manuscript.py` both
hardcoded a power constant of 1.533. That is `t.ppf(0.90, 4)` and corresponds to 88.9 % power,
not the ~80 % the methods section states, so every minimum detectable effect emitted before
this date was about 16 % too large, in the direction that flatters a null. Both now derive the
quantile from the actual degrees of freedom. Re-emit `values.md` before quoting any MDE.
