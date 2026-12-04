# Test-partition and map E metrics

Scripts that recompute the held-out test metrics of the stored PCA-Random Forest and CNN, and the
comparison of every method with the registered SEM phase on evaluation map E. Run them from any
directory with the exact RF stack (scikit-learn 1.5.0, NumPy 1.26.4), which is required to load the
stored forest and PCA objects; all run on CPU. Results are written as JSON to `Outputs/Validation/01_test_and_mapE_metrics/`.

```
python Validation/01_test_and_mapE_metrics/test_metrics.py
```

| script | what it computes | article location | runtime |
|---|---|---|---|
| `test_metrics.py` | RF and CNN accuracy, balanced accuracy, F1, ROC-AUC, Brier score with 95% bootstrap CIs, confusion matrices, ten-bin ECE on the 216-curve test partitions | Section 4.3, Table 3; Supplementary Section 6, Supplementary Table 1; Supplementary Sections 3 and 10 (ECE) | about 1 min |
| `mapE_auc_delong.py` | Map E ROC-AUC against the SEM phase (depth-averaged H and E, out-of-fold logistic, RF, CNN) with bootstrap CIs; paired DeLong tests and CIs of the differences; clear-phase ROC-AUC | Section 4.5, Table 3; Supplementary Section 6, Supplementary Table 1 | about 2 min |
| `clear_phase_agreement.py` | Phase agreement on the 241 clear-phase indents (k-means, GMM, skew-normal, RF, CNN; raw and balanced), paired RF/CNN bootstrap and exact McNemar test; transition-subset ROC-AUC with CIs | Section 4.5; Section 5 and Table 3; Supplementary Section 6, Supplementary Table 1 | about 2 min |
| `rf_cnn_agreement.py` | Pearson r, same-phase fraction and Cohen's kappa between the RF and CNN probabilities; agreement on clear and transition indents and by confidence | Section 4.3.2, Figure 5f | seconds |
| `hardness_threshold_comparison.py` | Youden threshold on the depth-averaged hardness, fraction of indents where RF and CNN depart from it, SEM agreement on those indents, Spearman correlations with hardness | Section 5 (Discussion); Supplementary Section 4 | seconds |
| `wc_class_hardness_spread.py` | Hardness at the window end of the 588 labelled WC curves and its Spearman correlation with the stored forest probability; hardness range and probability trends of the clearly WC indents of map E | Section 4.2; Supplementary Section 4 | about 3 min |

`_helpers.py` holds the shared functions (map E table, clear-phase mask, DeLong test, bootstrap,
unsmoothed hardness reader that follows `Pipelines/RF/functions.py`).

Bootstrap seeds are fixed in each script and listed in its docstring.
