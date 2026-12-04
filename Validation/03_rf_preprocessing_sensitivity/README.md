# Sensitivity of the PCA-Random Forest to preprocessing, spatial blocking, acquisition order and the area function

All scripts use the exact RF stack (Python 3.12, scikit-learn 1.5.0, NumPy 1.26.4, pandas 2.2.2, SciPy 1.13.1), read the deposited `Data/` and `Outputs/RF/trained_models/`, and write one JSON file each to
`Outputs/Validation/03_rf_preprocessing_sensitivity/`. Run them from any directory, for example
`python Validation/03_rf_preprocessing_sensitivity/01_trained_forest_smoothing.py`.
`_helpers.py` holds the shared reading and preprocessing (taken from `Pipelines/RF/functions.py`) and the
blocked cross-validation on map E. Runtimes are wall-clock times of one run on a desktop workstation.

| script | what it computes | article location | runtime |
|---|---|---|---|
| `00_check_preprocessing.py` | identity of the curves of `_helpers.py` and `functions.process_test_file` (1701 curves), the 861/216 partition, and the deposited forest against `RF_pWC` of map E (ROC-AUC 0.784) | Methods 3.1; prerequisite | 1 min |
| `01_trained_forest_smoothing.py` | deposited forest on map E with a second Savitzky-Golay pass (21 points) and with unsmoothed curves: ROC-AUC 0.784 to 0.783, mean change of P 0.011; unsmoothed 0.70, mean change 0.26 | Supplementary Section 15 | 20 s |
| `02_popin_component_blocked_cv.py` | phase information in the fine-scale (pop-in) residual of the hardness curves, map E, 5 row-band blocked CV: normalised shape 0.52 to 0.60, amplitude 0.87 | Supplementary Section 15 | 2 min |
| `03_no_smoothing_blocked_cv.py` | forest retrained on map E with and without smoothing, 5 row-band blocked CV, seeds 42 to 51: 0.79 against about 0.77 | Supplementary Section 15 | 8 min |
| `04_blocked_cv_guard_row.py` | blocked CV of the labelled set with 3, 5 and 10 bands of whole rows and a guard row: 0.980 ± 0.015, 0.982 ± 0.007, 0.981 ± 0.018; random 5-fold 0.982 ± 0.006 | Supplementary Section 15; Methods 3.1 | 25 s |
| `05_acquisition_order.py` | WC probability of the deposited forest on maps A to E: neighbour correlation 0.04 (map E), 0.17 and 0.15 (maps A and B), at most about 0.1 on unlabelled indents; additional check (not in the article): predecessor in acquisition order against adjacent-row neighbour, Wilcoxon P 0.23 to 0.83 | Supplementary Section 15 (neighbour correlations) | 35 s |
| `06_area_function_perturbation.py` | deposited forest on map E with a contact area perturbed by eps (20 nm / hc)^q: ROC-AUC, mean abs(dP), phase changed (±10%: AUC change ≤ 0.011, 3 to 7%; ±20%: about 0.02, 6 to 10.1%, 63/624) | Supplementary Table 3 (RF columns); Supplementary Section 8; main-text limitations paragraph | 40 s |
| `07_hardest_curves.py` | 15 hardest indents of map E: forest P 0.45 to 0.88, network 0.90 to 1.00, forest without normalisation 0.94 to 1.00; softening ratio 0.74 against 0.58; additional outputs (not article numbers): forest median 0.73, Spearman ρ with the ratio -0.48 (network 0.06) | Discussion, Section 5 (Figure 8d paragraph); Supplementary Section 4 | 35 s |
