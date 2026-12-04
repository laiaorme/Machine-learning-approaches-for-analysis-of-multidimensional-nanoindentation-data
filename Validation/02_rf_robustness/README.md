# 02_rf_robustness: robustness of the PCA-Random Forest

Scripts for the retraining, transfer, feature-redundancy, physical-descriptor and SHAP analyses of the
PCA-Random Forest. They read the raw curves in `Data/` and the stored model in `Outputs/RF/`, and write
JSON files to `Outputs/Validation/02_rf_robustness/`. Shared preprocessing is in `_helpers.py`
(normalisation and resampling imported from `Pipelines/RF/functions.py`).

Environment: exact RF stack (Python 3.12, scikit-learn 1.5.0, NumPy 1.26.4, pandas 2.2, shap 0.46).
The stored pickles and the exact reproduction of the reference forest require scikit-learn 1.5.0 and
NumPy 1.26.4. Run from the repository root, for example
`python Validation/02_rf_robustness/leave_one_condition_out.py`.

| Script | What it computes | Article location | Runtime |
|---|---|---|---|
| `retrain_reproducibility.py` | Split check against the deposited partition; stored model on test and map E; retraining reproduces the stored PCA and all 216 + 624 probabilities; forests with seeds 0 to 19 (map-E ROC-AUC 0.781 +/- 0.002, ARI 0.93) | Supplementary Section 7; Table 3 (robustness) | about 20 s |
| `leave_one_condition_out.py` | Leave-one-condition-out, leave-one-map-out, condition signature (5-fold CV) and map-E ROC-AUC for the 20 to 100 nm and 20 to 80 nm windows | Supplementary Section 7, Supplementary Table 2 | about 1 min |
| `feature_redundancy_ablation.py` | Correlation and VIF of the 20 PCA scores; per-curve H-S correlation; forests on hardness only, stiffness only and both; paired DeLong tests | Supplementary Section 9, Supplementary Table 4 (rows 1 to 3); Section 3.1 | about 35 s |
| `physical_descriptors.py` | Eight physical descriptors (S^2/P, log slopes, H30/H80, dS/dh) as forest inputs; paired DeLong against the PCA-Random Forest, the CNN and the hardness on map E; Spearman correlation on transition indents | Supplementary Section 9, Supplementary Table 4 (rows 4 to 6); Discussion | about 1.5 min |
| `shap_pca.py` | PCA variance and loadings, TreeSHAP ranking and interactions, sign change of the PC1H contribution, depth occlusion; compared with `Outputs/RF/interpretability_outputs/shap_pca_results.json` | Section 4.4.1, Figure 6; Supplementary Fig. 6a; Supplementary Section 4 (depth occlusion) | about 7 min |
| `compute_time.py` | Wall-clock time of parsing, fitting and prediction (hardware dependent) | Table 3 (compute time); Methods 3.2.2 | about 1.5 min |

Notes
- Bootstrap intervals use 2000 resamples with fixed seeds. The map-E interval of the reference model
  quoted in Supplementary Tables 2 and 4, [0.740, 0.827], is the 5000-resample interval of
  Supplementary Table 1; the 2000-resample intervals computed here are [0.741, 0.828] and [0.740, 0.829].
- `compute_time.py` measures the machine it runs on, so its values vary between machines and runs.
