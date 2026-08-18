# Figure captions, diagnostics

**Risk stratification by predicted score**  
`F15_kaplan_meier.pdf` (renamed from F12_kaplan_meier; F12 is now the dissertation's Figure 12)  
Risk tertiles assigned within each fold, then pooled. High versus low risk, log-rank chi-squared = 10.7, p = 0.0011.  

**released config, lr 1e-5**  
`F16_training_curves.pdf` (renamed from F13_training_curves; F13 is now the dissertation's Figure 13)  
Genomics-only branch, fold 0. The training curve is accumulated across an epoch with dropout active while the optimiser updates after every patient, whereas validation is evaluated on a fixed checkpoint with dropout off. The two are therefore not comparable measures of fit and their ordering carries no information; the panels are shown only to illustrate the two optimisation schedules.  

**Concordance of sixteen pathway resources against two controls**  
`F8_grouping_vs_controls.pdf`  
Diamonds are controls. Raw genes 0.597, random sets 0.598; the two differ by +0.001 (p = 0.94), so grouping alone buys nothing measurable. 10 of 16 resources sit above the random line and none survives correction across the family (smallest Holm p = 0.24). Cytobands (c1 positional) group genes by chromosomal address and carry no pathway biology; theirs is the only nominal difference (-0.074, p = 0.015 uncorrected). Bars are ±1 SE across folds and describe each resource's fold-to-fold spread, not the uncertainty of any difference. On the image side, mean pooling reaches 0.604.  
