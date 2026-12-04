# Validation

Scripts that recompute the main values reported in *Machine-learning approaches for analysis of
multidimensional nanoindentation data* (Materials & Design) and its Supplementary Information from
the deposited data and models. Each unit has its own `README.md` listing every script, what it
computes, its article location and its runtime.

The scripts use repository-relative paths (`ROOT` in each `_helpers.py` is the repository root) and
need `Data/` and `Outputs/` from Zenodo (DOI 10.5281/zenodo.20815181) unpacked at the repository
root. They can be run from any directory, for example
`python Validation/01_test_and_mapE_metrics/test_metrics.py`. Results are written as JSON and CSV
files to `Outputs/Validation/<unit>/`. The feature caches in `Outputs/Validation/04_cnn_stored_model/cache/` are
not deposited; `s01` and `s03` of that unit regenerate them.

Environments: `requirements.txt` pins the exact RF stack (Python 3.12, scikit-learn 1.5.0,
NumPy 1.26.4, shap 0.46.0), which is required to load the stored Random Forest and PCA objects.
Unit 04 also needs `requirements-cuda.txt` (PyTorch 2.6.0, torchvision 0.21.0, CUDA 12.4).
Runtimes are wall-clock times of one run on a desktop workstation.

| Unit | What it reproduces | Article / SI location | Environment | Runtime |
|---|---|---|---|---|
| `01_test_and_mapE_metrics` | Test-partition metrics of the stored RF and CNN with bootstrap intervals and ECE; map E ROC-AUC against the SEM phase with DeLong tests; clear-phase agreement; RF/CNN agreement; hardness-threshold comparison | Sections 4.2, 4.3, 4.5, 5; Table 3; Figure 5f; Supplementary Sections 3, 4, 6, 10; Supplementary Table 1 | `requirements.txt`, CPU | about 10 min |
| `02_rf_robustness` | RF retraining and seed variation, leave-one-condition-out and leave-one-map-out, feature redundancy, physical descriptors, SHAP on the PCA scores, compute time | Section 4.4.1; Figure 6; Table 3; Methods 3.2.2; Supplementary Sections 4, 7, 9; Supplementary Tables 2, 4 | `requirements.txt`, CPU | about 12 min |
| `03_rf_preprocessing_sensitivity` | RF sensitivity to smoothing, pop-in residuals, row-band blocked cross-validation, acquisition order and area-function error; hardest curves of map E | Methods 3.1; Discussion (Section 5); Supplementary Sections 4, 8, 15; Supplementary Table 3 (RF columns) | `requirements.txt`, CPU | about 14 min |
| `04_cnn_stored_model` | Stored CNN: inference window and features, test partition and calibration, Monte Carlo dropout on map E, uncertainty filter and threshold grid, GASF resizing, area-function error; retrained network (`s08`) and CNN leave-one-condition-out (`s09`) | Methods 3.1, 3.2.1; Section 4.3; Figures 5e, 7d; Supplementary Sections 2, 3, 7, 8, 10, 12; Supplementary Tables 1, 2, 3, 6 | `requirements.txt` + `requirements-cuda.txt`; the deposited results were computed with scikit-learn 1.9.1 and NumPy 2.5.4; GPU for `s01`, `s07`, `s08`, `s09` | about 25 min for `s01` to `s07`; `s08` about 15 min (NVIDIA T1000) |
| `05_scalar_baselines_and_acquisition` | Acquisition parameters of maps A-E, definition of the depth-averaged hardness, scalar segmentations of map E (k-means, GMM, skew-normal, logistic) and their Table 3 rows | Section 2; Sections 4.1, 4.5, 5; Figures 3, 8a; Table 3; Supplementary Sections 4, 5, 6, 7, 8, 11; Supplementary Table 1; Supplementary Fig. 8 | `requirements.txt`, CPU | about 2 min |
| `06_fib_array` | 5 x 5 FIB-sectioned array: hardness and WC-fraction correlations, RF probability on the KLA curves, depth-band WC fractions from the FIB images, surface-WC subgroup | Supplementary Section 13; Supplementary Tables 7, 8; Discussion | `requirements.txt`, CPU | under 1 min |
| `07_sem_registration` | Independent registration of the map E micrograph to the indent grid and per-indent WC area fraction; consistency of the deposited fractions with the stated definition | Methods Section 3.3 | `requirements.txt`, CPU | under 1 min |

## What is not reproduced exactly

- Three lower bounds of the PCA-RF test-partition intervals in Supplementary Table 1 differ in the last digit from `01_test_and_mapE_metrics/test_metrics.py` (balanced accuracy 90.3 printed, 90.1 recomputed; F1 0.914 and 0.913; ROC-AUC 0.984 and 0.983, also quoted in Supplementary Table 4). The printed intervals come from an earlier bootstrap run whose script is not preserved; the difference is within the Monte Carlo error of a 5000-resample interval. Point values and the other bounds are identical.
- The CNN bootstrap intervals of Supplementary Table 1 come from the training-image (matplotlib) rendering of the 216 test curves, reproduced by `04_cnn_stored_model/s02_test216_and_calibration.py`. `01_test_and_mapE_metrics/test_metrics.py` uses the deposited probabilities of the direct rendering, whose ROC-AUC and Brier lower bounds are 0.001 lower (0.974 and 0.011); point values are identical.

- Retrained networks: the retrained-network comparison (Supplementary Section 10, `04_cnn_stored_model/s08`)
  and the CNN leave-one-condition-out (Supplementary Section 7, network rows of Supplementary Table 2,
  `s09`) are GPU trainings and are not bit-reproducible (cuDNN). Three reruns of `s08` gave ROC-AUC
  0.810 to 0.833, 35 to 42% retained and r 0.91 to 0.94. `s09` was not rerun for this deposit. The
  stored network itself (`s01` to `s07`) is reproduced exactly.
- Compute times: the times of Table 3 (`02_rf_robustness/compute_time.py`,
  `05_scalar_baselines_and_acquisition/scalar_baselines_table3.py`) depend on the hardware.
- SEM registration: `07_sem_registration/sem_registration_mapE.py` is an independent
  reimplementation. The deposited per-indent `wc_fraction` comes from the original registration
  (agreement r = 0.954, 93.9% same phase); `deposited_fraction_consistency.py` checks the deposited
  values against the stated definition.
- FIB array: the surface and sub-surface WC fractions of the Index sheet of
  `Data/FIB_array_5x5/KLA_iNano_WC20Co_5x5_FIB-sectioned_indents.xlsx` are input data from a manual
  classification and are not recomputed.
- Supplementary Section 5 reports 82 indents that differ between the three-component GMM and the
  three-cluster k-means map; the refitted three-component GMM gives 83, because the partition array
  drawn in Figure 8a is not deposited.
- Not covered by a deposited script: the PCA-Random Forest retrained over the window of the network and the forests grown with 21 other seeds (Section 4.5; Supplementary Section 6, post-hoc row of Supplementary Table 1), the cross-condition hardness comparison and the thinning and noise augmentation of Supplementary Section 7, the impression-area check of Supplementary Section 8 and the reliability against the micrograph of Supplementary Section 14 (Supplementary Fig. 10).
