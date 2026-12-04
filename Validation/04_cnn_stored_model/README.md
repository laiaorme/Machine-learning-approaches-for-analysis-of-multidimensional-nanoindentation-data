# Stored CNN: inference window, test partition, calibration, Monte Carlo dropout and sensitivity checks

These scripts evaluate the stored dual-branch GASF-ResNet34
(`Outputs/CNN/trained_models/Hardmetal-resnet34_custom-2curves.pth`) at the window it was trained on:
every point above 10 nm contact depth, no upper limit. The network definition and the preprocessing
(row filter, Savitzky-Golay smoothing, GASF, viridis rendering, ImageNet normalisation) are imported from
`Pipelines/CNN`. Shared helpers are in `_helpers.py`. Results are written to
`Outputs/Validation/04_cnn_stored_model/`, and intermediate features to its `cache/` subfolder.

Environment: CNN stack (PyTorch 2.6.0 + CUDA 12.4, scikit-learn 1.9.1, NumPy 2.5.4, pyts 0.14.1; listed in `requirements-cuda.txt`). With features computed on a CPU instead of the GPU, per-indent values differ by about 1e-5 and all reported values are unchanged. Run the scripts from
this folder, in numerical order: `s01` writes the feature cache and `s03` writes the Monte Carlo cache that
later scripts read. The Monte Carlo passes run on the CPU with a seeded `torch.Generator`, so `s03` to `s05`
reproduce the deposited files exactly.

| script | what it computes | article location | runtime |
|---|---|---|---|
| `s01_features_and_window.py` | backbone features of the 1078 labelled curves and of map E (window > 10 nm); eval-mode check against the deposited map E file; direct vs matplotlib rendering | Methods Section 3.1 (window); Supplementary Section 12 (0.0015 rendering change) | about 3 min (GPU) |
| `s02_test216_and_calibration.py` | 862/216 partition, eval-mode test 96.30% (208/216) and training partition 99.07% (854/862), test metrics with bootstrap intervals, MC mean vs eval mode, temperature/Platt/isotonic calibration (ECE 0.033 -> 0.028/0.027/0.027), calibrators applied to map E (phase changed 0/0.5/4.3%), ECE vs SEM 0.20 | Results 4.3; Supplementary Table 1; Supplementary Section 3 | about 6 min |
| `s03_mapE_mc_dropout.py` | Monte Carlo dropout T = 35, seeds 0-49 and 5000-pass reference; `Results_mapE_MC_T35_seed0.csv`; ROC-AUC vs SEM 0.824 [0.788, 0.859], clear-phase agreement 93.8% | Methods 3.2.1; Figures 5e, 7d; Supplementary Table 1 | about 3 min |
| `s04_uncertainty_filter.py` | filter H < 0.3, MI < 0.001: 356/624 (190 WC, 166 binder), 57%, 95.7% [92.0, 98.6]; 352 +/- 4 over 50 runs; T dependence; `filter_stability.json`; Supplementary Fig. 2c hardness at 100 nm | Methods 3.2.1; Supplementary Sections 2 and 10 | about 6 min |
| `s05_threshold_grid.py` | retained fraction and clear-phase agreement over the threshold grid; `threshold_grid.csv` (89.8% at MI 1e-5, 171 retained) | Supplementary Section 10, Supplementary Table 6 | about 1 min |
| `s06_gasf_resizing.py` | native GASF size N, energy above the Nyquist limit of the 224 grid, diagonal RMS after a bilinear round trip | Methods 3.2.1; Supplementary Section 12 | about 2 min (CPU) |
| `s07_area_function_cnn.py` | stored network on map E curves with a perturbed area function | Supplementary Section 8, Supplementary Table 3 (CNN columns) | about 3 min (GPU) |
| `s08_retrained_network.py` | one network retrained with the settings of the main text, compared with the stored one on map E (mean of 20 MC runs) | Supplementary Section 10 (0.824, 93.8%, r 0.94, 7%; stored 0.825, 94.6%, 56%); approximate, not bit-reproducible (cuDNN): three reruns gave ROC-AUC 0.810 to 0.833, retained 35 to 42%, r 0.91 to 0.94 | about 15 min (single job, NVIDIA T1000) |
| `s09_cnn_leave_condition_out.py` | network retrained on one acquisition condition and tested on the other, three seeds each | Supplementary Section 7, Supplementary Table 2 (network rows) | not rerun for this deposit (six GPU trainings) |

Scripts `s08` and `s09` retrain the network on the GPU. cuDNN autotuning makes GPU training not
bit-reproducible, so a rerun reproduces their values only to within the variation between trainings;
the stored network itself (`s01` to `s07`) is reproduced exactly.

The bootstrap intervals of the CNN rows of Supplementary Table 1 correspond to the matplotlib rendering of
the training images (`eval_mode_training_image_rendering` in `s02_test216_and_calibration.json`, ROC-AUC
[0.975, 0.999], Brier [0.012, 0.048]); the direct rendering gives the same point values and accuracy, with
interval limits differing in the third decimal.
