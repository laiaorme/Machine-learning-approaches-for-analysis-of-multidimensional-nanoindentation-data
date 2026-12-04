# Machine-learning approaches for analysis of multidimensional nanoindentation data

This repository provides Python workflows for the analysis and classification of depth-dependent nanoindentation measurements, developed using experimental data from WC–Co cemented carbides.

The project explores how the evolution of hardness and contact stiffness with indentation depth can provide information beyond conventional analyses based on individual mechanical properties.

Three complementary approaches are implemented:

- **PCA–Random Forest (RF):** Supervised classification using principal-component representations of hardness and stiffness curves.
- **GASF–ResNet34 (CNN):** Supervised classification using Gramian Angular Summation Field images generated from the same curves.
- **Unsupervised clustering:** K-means and Gaussian Mixture Models (GMM) applied to the depth-averaged hardness and, optionally, to the elastic modulus and depth-dependent curve features.

The workflows were developed for the research presented in *Machine-learning approaches for analysis of multidimensional nanoindentation data* by Ortiz-Membrado et al., accepted for publication in *Materials & Design*. The repository also includes additional exploratory clustering configurations and a `Validation/` folder with the scripts that recompute the values reported in the article and its Supplementary Information.

The code can be used to **reproduce the original analyses, train new models using compatible experimental data, or apply the provided pretrained models to new nanoindentation measurements**.

Experimental datasets, training labels, trained models, and supporting results are available on **[Zenodo (DOI: 10.5281/zenodo.20815181)](https://doi.org/10.5281/zenodo.20815181)**.

**License:** the code in this repository is released under the MIT License (`LICENSE`); the data deposited on Zenodo are released under CC BY 4.0.

---

## 1. Repository structure

The repository separates experimental data, analysis pipelines, validation scripts, and generated results.

```text
project-root/
├── Data/
│   └── Extract-slice-results.py
│
├── Pipelines/
│   ├── RF/
│   │   ├── 01_train_test/
│   │   ├── 02_predict_new_map/
│   │   └── 03_interpretability/
│   │
│   ├── CNN/
│   │   ├── 01_curves_to_images/
│   │   ├── 02_ResNet_training_GAF/
│   │   └── 03_ResNet_testing/
│   │
│   └── Clustering/
│       ├── clustering_utils.py
│       ├── GMM_PCA.py
│       ├── kmeans_PCA.py
│       └── plot_cluster_curves.py
│
├── Validation/
│   ├── 01_test_and_mapE_metrics/
│   ├── 02_rf_robustness/
│   ├── 03_rf_preprocessing_sensitivity/
│   ├── 04_cnn_stored_model/
│   ├── 05_scalar_baselines_and_acquisition/
│   ├── 06_fib_array/
│   ├── 07_sem_registration/
│   └── README.md
│
├── Outputs/
│   ├── RF/
│   ├── CNN/
│   └── Clustering/
│
├── LICENSE
├── README.md
├── requirements.txt
└── requirements-cuda.txt
```

The main directories have the following purposes:

| Directory | Description |
|---|---|
| `Data/` | Experimental nanoindentation measurements, training labels, extracted properties, and SEM and FIB images |
| `Pipelines/RF/` | PCA–Random Forest training, prediction, and interpretability |
| `Pipelines/CNN/` | GASF image generation, ResNet34 training, and evaluation |
| `Pipelines/Clustering/` | Unsupervised K-means and GMM analysis |
| `Validation/` | Scripts that recompute the main values reported in the article and Supplementary Information (Section 10) |
| `Outputs/` | Trained models, predictions, evaluation results, and validation results |

**The experimental data and generated outputs are not stored directly on GitHub.** The corresponding `Data/` and `Outputs/` contents must be downloaded from Zenodo and unpacked at the repository root, or regenerated using the provided scripts.

The extraction utility `Extract-slice-results.py` is retained in `Data/` as part of the source code.

## 2. Experimental data and Zenodo

**Data repository:** https://doi.org/10.5281/zenodo.20815181

### Experimental dataset

The workflows were developed using nanoindentation measurements acquired on WC–20Co cemented carbides with a FemtoTools FT-NMT04 nanoindenter operating in continuous stiffness measurement (CSM) mode.

Five indentation maps (A–E), each containing 625 indentations on a 25 × 25 grid, were acquired under two experimental configurations.

- **Maps A–B:** 1 µm indentation spacing, displacement-controlled to 100 nm; the maximum contact depth reached is about 83 nm.
- **Maps C–E:** 2 µm indentation spacing, displacement-controlled to 150 nm; the maximum contact depth reached is about 130 nm.

Maps A–D were used to construct the supervised training and test datasets. Map E was excluded from supervised model development and reserved for independent evaluation. Map E test 256 is a failed indent and is excluded, leaving 624 evaluated indents.

The supervised dataset contains **1,078 manually classified indentation curves**, with the following labels:

| Class | Mechanical response | Samples |
|---|---|---:|
| `0` | Binder-dominated | 490 |
| `1` | WC-dominated | 588 |

| Map | Binder-dominated | WC-dominated |
|---|---:|---:|
| A | 120 | 302 |
| B | 83 | 0 |
| C | 135 | 286 |
| D | 152 | 0 |

Ambiguous and transitional curves were excluded from supervised training. The two classifiers use different depth windows and partitions:

- **RF:** contact depth 20–100 nm, with 169 points per curve after resampling. The RF uses 1,077 curves (`Map-A_Test255` is a failed contact), split 861 / 216 with a per-class 80/20 split (test partition: 118 WC, 98 binder).
- **CNN:** every point above 10 nm contact depth, up to the maximum depth reached by the indent. The CNN uses all 1,078 curves, split 862 / 216 at random (unstratified, seed 42).

### Test-file numbering

Each map folder contains one FemtoTools TXT file per indent, named `<prefix>_N.txt`. The file `<prefix>_N.txt` is test `N` (`TestN`, for example `Map-A_Test255` in `training_labels.xlsx`), numbered from 0 in acquisition order on the 25 × 25 grid, which is scanned in a serpentine pattern.

### Data organization

The data available on Zenodo should be unpacked at the repository root, preserving the original folder structure.

The expected experimental inputs include:

```text
Data/
├── Map-A/
├── Map-B/
├── Map-C/
├── Map-D/
├── Map-E/
├── FIB_array_5x5/
│   ├── FIB_images/
│   ├── KLA_iNano_WC20Co_5x5_FIB-sectioned_indents.xlsx
│   ├── per_indent_WC_fraction_by_depth_band.csv
│   └── README.txt
├── SEM images/                  (separate archive on Zenodo)
│   ├── Labeled/
│   ├── Plane/
│   └── Scale/
├── Extract-slice-results.py
├── Map-E_per_indent_SEM_registration.csv
├── Results_2025-03-11,13h03m03s.txt
├── slice_mapE.txt
└── training_labels.xlsx
```

- **`Map-A/` to `Map-E/`:** Individual FemtoTools TXT files containing depth-dependent nanoindentation measurements (625 per map).
- **`training_labels.xlsx`:** Selected indentation tests and manually validated class assignments used for supervised learning.
- **`Results_2025-03-11,13h03m03s.txt`:** Instrument-exported summary of indentation measurements.
- **`slice_mapE.txt`:** Extracted experimental properties and spatial coordinates for Map E.
- **`Map-E_per_indent_SEM_registration.csv`:** One row per evaluated Map E indent (624): grid position, depth-averaged H and E, the scalar segmentations (`kmeans_class`, `gmm_class`, `gmm_pWC`, `skewnorm_class`, `skewnorm_pWC`), the RF and CNN WC probabilities (`RF_pWC`, `CNN_pWC`), and the SEM-registered WC area fraction and phase (`wc_fraction`, `sem_phase_WC`).
- **`FIB_array_5x5/`:** A separate 5 × 5 array measured on a KLA iNano, with the 20 indents cross-sectioned by FIB, the FIB and top-view images, and the per-indent WC fractions by depth band (described in its `README.txt`).
- **`SEM images/`:** SEM images of the indentation regions of maps A–E: `Plane/` micrographs, `Scale/` images with scale bars, and `Labeled/` images with the test numbers, for correlating indentation positions with the observed microstructure. They are distributed as a separate archive on Zenodo and should be unpacked into `Data/`.

The GASF images used to train the CNN are **not** deposited on Zenodo; they are regenerated by `Pipelines/CNN/01_curves_to_images/` (Section 6.1). Trained models and prediction results are provided separately under `Outputs/`.

### Nanoindentation results extraction (optional)

`Data/Extract-slice-results.py` is a preprocessing utility used to extract selected measurements from the original FemtoTools summary export.

The script identifies the indentation array and test number from the `Identifier/Index` field, selects the specified array (currently array 17, corresponding to Map E), and calculates the sample elastic modulus from the exported reduced modulus using the sample Poisson's ratio (0.3) and diamond indenter properties (1140 GPa, 0.07).

The resulting `slice_mapE.txt` contains:

`TestID`, `X`, `Y`, `DEPTH`, `STIFFNESS`, `HARDNESS`, `MODULUS`

**This processed file is already provided on Zenodo.** The extraction script is included for transparency and for regenerating the extracted measurements or processing other indentation arrays.

The script requires access to the original export from its working directory.

**Important:** This utility extracts summary measurements, not complete load–displacement or CSM curves. The original summary export does not contain a `LOAD` column. The output fields `DEPTH` and `STIFFNESS` originate from `Contact Point [um]` and `stiffness [-]`, respectively; their physical interpretation and units should be verified before use.

`HARDNESS` and `MODULUS` are the depth-averaged values used in the article: the means of the CSM hardness and modulus over the loading segment from 40 nm contact depth to peak load, with `MODULUS` converted to the sample modulus (ν = 0.3).

## 3. Requirements and computational environment

The workflows are implemented in Python. The published results were obtained with **Python 3.12** and the package versions pinned in `requirements.txt`.

Dependencies are organized into two files:

| File | Purpose |
|---|---|
| `requirements.txt` | Pinned Python dependencies for data processing, machine learning, and visualization (scikit-learn 1.5.0, NumPy 1.26.4, shap 0.46.0 and others) |
| `requirements-cuda.txt` | PyTorch 2.6.0 and torchvision 0.21.0 built for CUDA 12.4, the versions used for the CNN inference reported in the article |

```text
pip install -r requirements.txt
pip install -r requirements-cuda.txt
```

scikit-learn 1.5.0 and NumPy 1.26.4 are required to load the stored Random Forest and PCA objects in `Outputs/RF/trained_models/`.

The PCA–Random Forest and clustering workflows can be executed on CPU.

The CNN supports NVIDIA CUDA acceleration, which is recommended for model training but is not required for CPU-based inference.

The CNN development environment has also been tested using PyTorch 2.11.0 with CUDA 13.0 on an NVIDIA RTX PRO 500 GPU.

Compatibility with other Python, PyTorch, and CUDA versions may require adjustments.

## 4. Using the workflows

The three pipelines are independent and can be used separately according to the analysis required.

### Reproducing the original analyses

The experimental datasets, trained models, and supporting results can be downloaded from Zenodo.

Each pipeline includes the scripts required for data preparation, model training or fitting, evaluation, and visualization.

Previously trained models can be reused without repeating the corresponding training stages. The main values reported in the article are recomputed by the scripts in `Validation/` (Section 10).

### Training new models

The supervised RF and CNN workflows can be adapted to train new classifiers using compatible depth-dependent nanoindentation measurements and corresponding class labels.

- **RF:** Preprocesses labeled hardness and stiffness curves, fits PCA transformations, and trains a Random Forest classifier.
- **CNN:** Converts labeled hardness and stiffness curves into GASF images and trains a dual-branch ResNet34 network.
- **Clustering:** Groups indentation measurements using K-means or GMM without requiring labeled training data.

Input paths, dataset selection, and relevant analysis parameters are configurable within the scripts.

### Applying pretrained models to new data

Previously trained classifiers are available in:

- `Outputs/RF/trained_models/`
- `Outputs/CNN/trained_models/`

The RF model requires the saved Random Forest classifier and its corresponding PCA transformations. The CNN requires the trained ResNet34 checkpoint.

The prediction scripts can apply these models to new indentation measurements without retraining, provided the input format and preprocessing remain compatible with the original training data.

**The provided pretrained models were developed using WC–Co measurements.** Their applicability to other materials, indentation instruments, or acquisition configurations requires additional validation. Retraining is recommended when the new data differ substantially from the original experimental conditions.

## 5. Supervised PCA–Random Forest (RF)

The PCA–RF workflow provides a computationally efficient and interpretable approach for classifying depth-dependent nanoindentation responses.

Hardness and contact stiffness curves between 20 and 100 nm contact depth are preprocessed, normalized independently, and resampled to 169 points per curve. Principal Component Analysis (10 components) is applied separately to each signal, and the resulting PCA scores are concatenated to train a binary Random Forest classifier.

The resulting model provides class probabilities for individual indentation measurements.

### 5.1. Training and evaluation

Location: `Pipelines/RF/01_train_test/`

| Script | Purpose |
|---|---|
| `PCA_EVR.py` | Examines explained variance to support the selection of PCA components |
| `main_PCA_RF.py` | Preprocesses labeled curves, trains the PCA–RF classifier, and evaluates its performance |

The training workflow follows these stages:

1. Load the labeled indentation curves (1,077 valid curves).
2. Apply depth filtering (20–100 nm contact depth), smoothing, and normalization, and resample to 169 points.
3. Split the curves per class into 861 training and 216 test curves (random state 42).
4. Fit separate PCA transformations to hardness and stiffness using the training subset.
5. Combine the PCA features and train the Random Forest.
6. Evaluate the classifier on the held-out test subset.

The trained models, dataset partitions, and evaluation results are stored under `Outputs/RF/`. With the pinned stack, retraining reproduces the stored PCA and Random Forest and their probabilities exactly. Running the scripts of Sections 5.1 and 5.2 overwrites the deposited files in `Outputs/RF/`; keep a copy of the Zenodo `Outputs/` to compare against. The deposited `train_split.csv` is sorted by name, and the deposited map E prediction file keeps only the probability columns.

### 5.2. Prediction on an independent map

Location: `Pipelines/RF/02_predict_new_map/`

| Script | Purpose |
|---|---|
| `predict_new.py` | Applies the trained PCA and Random Forest models to new indentation curves |
| `confidence_curves.py` | Visualizes hardness and stiffness curves according to predicted probabilities or uncertainty |
| `scatter_confidence.py` | Generates scatter plots relating classification results and confidence metrics |

The prediction workflow uses the fitted PCA transformations and Random Forest classifier to generate class probabilities for new indentation measurements. `predict_new.py` also writes the PCA features of the valid indents (`X_mapE_feat.csv`), which are the input of `SHAP_analysis.ipynb`.

Map E is the default independent evaluation dataset.

### 5.3. Model interpretability

Location: `Pipelines/RF/03_interpretability/`

| Script | Purpose |
|---|---|
| `plot_pcloading.py` | Visualizes depth-dependent PCA loading profiles |
| `plot_uncertainty.py` | Examines prediction entropy and tree-subset variability |
| `SHAP_analysis.ipynb` | Uses SHAP to interpret the contribution of PCA features to model predictions |

PCA loadings help identify which depth regions contribute to the extracted features, while SHAP analysis evaluates their influence on the Random Forest predictions.

The tree-subset dispersion of the Random Forest is fixed by the vote fraction and adds no information beyond the predicted probability.

Shared preprocessing, classification, and evaluation functions are defined in `Pipelines/RF/functions.py`.

## 6. Supervised GASF–ResNet34 (CNN)

The CNN workflow classifies nanoindentation responses by transforming hardness and stiffness curves into Gramian Angular Summation Field (GASF) images.

The architecture consists of two independent ImageNet-pretrained ResNet34 branches, one for each curve type. Their extracted features are concatenated and passed to a final classification layer.

The workflow includes image generation, model training, probability calibration, independent-map prediction, and uncertainty analysis.

### 6.1. GASF image generation

Location: `Pipelines/CNN/01_curves_to_images/`

| Script | Purpose |
|---|---|
| `GAF-generate-train-images.py` | Converts labeled hardness and stiffness curves into GASF images |
| `visualize-single-test.py` | Visualizes the curve-to-image transformation for an individual test |

The preprocessing procedure includes depth filtering (every point above 10 nm contact depth, up to the maximum depth reached), Savitzky–Golay smoothing, normalization, and GASF transformation.

Each indentation test generates two images, one for hardness and one for stiffness, which are resized to 224 × 224 pixels for the ResNet34 architecture.

Generated images are organized by class under:

`Outputs/CNN/generated_images/Train_generated_images/`

**The generated training images are not deposited on Zenodo.** Run `GAF-generate-train-images.py` to regenerate them before training the CNN.

### 6.2. Model training and evaluation

Location: `Pipelines/CNN/02_ResNet_training_GAF/`

| Script | Purpose |
|---|---|
| `main_TrainEvalSave.py` | Main CNN training and evaluation workflow |
| `multiresnet34.py` | Definition of the dual-branch ResNet34 architecture |
| `custom_dataset.py` | Dataset preparation and paired-image loading |
| `utils.py` | Shared training and evaluation utilities |
| `output_logits_probs.py` | Exports predicted logits and class probabilities |
| `calibration_cv.py` | Performs cross-validated probability calibration analysis |
| `plot_metrics.py` | Visualizes training and evaluation metrics |
| `test_gpu.py` | Tests GPU availability |

The training procedure uses all 1,078 labeled curves with a random (unstratified) 80/20 split, seed 42: 862 training and 216 test curves.

The CNN is trained with cross-entropy loss (no label smoothing) and the Adam optimizer (learning rate 0.01, no weight decay); the learning rate is multiplied by 0.1 every 10 epochs, with batch size 32 and 25 epochs. These are the settings of the published model and the defaults of `main_TrainEvalSave.py`.

The 216 test curves were monitored at each epoch, but the final-epoch weights (epoch 25) were used; no checkpoint was selected on them.

Retraining the CNN on a GPU is not bit-reproducible (cuDNN), so a retrained network matches the published one only to within the variation between trainings.

The trained network checkpoint and the per-epoch training log are stored in:

- `Outputs/CNN/trained_models/Hardmetal-resnet34_custom-2curves.pth`
- `Outputs/CNN/trained_models/training_log.xlsx`

The deposited test-partition results are stored under `Outputs/CNN/test_set_results/`: `train_split.csv` and `test_split.csv` (the 862 / 216 partition), `test216_predictions_calibration.csv` (per-curve predictions of the stored network on the test partition), and `calibration_test216.json` (calibration results). `output_logits_probs.py` writes its per-curve export, `testsplit_outputs_logits_probs.xlsx`, to the same folder. The deposited files in `Outputs/CNN/test_set_results/` and `Outputs/CNN/map_E_predictions/` are outputs of `Validation/04_cnn_stored_model/` (`s02` to `s05`).

### 6.3. Independent prediction and uncertainty

Location: `Pipelines/CNN/03_ResNet_testing/`

| Script | Purpose |
|---|---|
| `main.py` | Applies the trained CNN to independent indentation measurements and estimates prediction uncertainty |
| `apply_calibration.py` | Applies post-hoc probability calibration |
| `utils_ResNet_test.py` | Shared functions for model evaluation and inference |

The independent evaluation workflow applies the trained CNN to Map E, with the training window (every point above 10 nm contact depth), and generates per-indent class probabilities. Inference runs in float32; mixed precision (`use_amp`) is off by default.

Monte Carlo dropout is used to characterize prediction variability through T = 35 stochastic forward passes, with seed 0.

The resulting uncertainty metrics include predictive entropy and mutual information. In this network the two rank the indents almost identically (Spearman 0.99).

The deposited Map E results are stored under `Outputs/CNN/map_E_predictions/`:

- `Results_mapE_MC_T35_seed0.csv`: per-indent mean WC probability, its standard deviation, entropies, mutual information, and eval-mode output for the 624 evaluated indents.
- `filter_stability.json` and `threshold_grid.csv`: stability of the uncertainty filter and its threshold grid.

`main.py` writes `Results_mapE_MC_logits.xlsx`, the input of `apply_calibration.py` and of the postprocessing scripts. It reproduces the deposited `Results_mapE_MC_T35_seed0.csv` within Monte Carlo noise (r = 0.999, one phase flip in 624), not bit for bit, because the deposited file was generated with a CPU random stream on cached features. `Validation/04_cnn_stored_model/s03_mapE_mc_dropout.py` reproduces the deposited file exactly. `main.py` writes all 625 map E tests; test 256 is a failed indent and is excluded in the article (624 indents), so drop it before filtering.

### 6.4. Postprocessing and visualization

Location: `Pipelines/CNN/03_ResNet_testing/postprocessing/`

| Script | Purpose |
|---|---|
| `confidence_curves.py` | Visualizes depth-dependent curves according to predicted confidence or uncertainty |
| `map_MC_filter.py` | Filters map predictions using Monte Carlo uncertainty criteria |
| `mean_tendencies.py` | Analyzes representative mechanical response trends |
| `scatter_confidence.py` | Visualizes predicted probabilities and associated mechanical properties |
| `scatter_num_tests.py` | Supports visualization of selected indentation subsets |

`map_MC_filter.py` applies the filter of the article: predictive entropy and mean entropy below 0.3 and mutual information below 0.001 (entropies in nats).

These scripts provide additional interpretation and visualization of the independent-map predictions and are not required for training the CNN.

## 7. Unsupervised clustering

The clustering pipeline explores data-driven grouping of nanoindentation responses without requiring supervised phase labels.

The analysis is implemented using **K-means clustering and Gaussian Mixture Models (GMM)** and is applied to the independent WC–Co Map E dataset.

Unlike the supervised RF and CNN workflows, clustering identifies groups based on similarities in the selected features rather than learning predefined WC- and binder-dominated classes.

The article uses K-means with two and three clusters and a two-component GMM on the depth-averaged hardness (Figure 3d,e; Supplementary Fig. 8a,b). The scripts default to this setting (`H_only`, two clusters). Figure 8a uses a three-component GMM on the depth-averaged hardness and modulus (`FEATURE_MODE = "HE_only"`, `N_CLUSTERS = 3` in `GMM_PCA.py`). The skew-normal mixture and the logistic (H, E) baselines are in `Validation/05_scalar_baselines_and_acquisition/`.

### 7.1. Input data and feature construction

Location: `Pipelines/Clustering/`

The pipeline uses:

- `Data/Map-E/`: Individual FemtoTools TXT files containing depth-dependent hardness and stiffness curves.
- `Data/slice_mapE.txt`: Test identifiers, spatial coordinates, depth-averaged hardness (H), and sample elastic modulus (E).

Files are matched automatically by test number. Hardness and modulus values are converted from MPa to GPa when required.

For the configurations that include curves, the preprocessing consists of:

1. Selection of the 20–100 nm contact-depth interval.
2. Rolling-median filtering and Savitzky–Golay smoothing.
3. Independent min–max normalization of hardness and stiffness curves.
4. Resampling to 169 depth points.
5. Standardization of the curve features and experimental H and E.

When scalar properties are combined with curve features, each standardized scalar is weighted by `sqrt(169)` to adjust its contribution relative to the curve vectors.

Four feature configurations are available:

| Configuration | Input features | PCA |
|---|---|---|
| `H_only` (default) | Depth-averaged hardness | No |
| `HE_only` | Depth-averaged hardness and elastic modulus | No |
| `curves_HE_PCA` | Hardness and stiffness curves + H + E | 4 components |
| `curves_HE_no_PCA` | Same combined features | No |

In the combined PCA configuration, dimensionality reduction is performed **jointly on the standardized and weighted feature matrix**, rather than independently on hardness and stiffness.

### 7.2. Clustering algorithms

**K-means clustering**

Implemented in `kmeans_PCA.py`.

K-means partitions the measurements by minimizing within-cluster squared distances.

Default configuration:

- Features: `H_only`
- Number of clusters: 2 (set `N_CLUSTERS = 3` for the three-cluster map of the article)
- Random state: 42
- Number of initializations (`n_init`): 20

All feature configurations are supported.

**Gaussian Mixture Models**

Implemented in `GMM_PCA.py`.

GMM represents the data using a mixture of Gaussian distributions and estimates component membership probabilities.

Default configuration:

- Features: `H_only`
- Number of components: 2
- Covariance type: full
- Random state: 42
- Covariance regularization enabled

Optional AIC and BIC analyses support exploration of the number of Gaussian components. An additional modified BIC criterion with a user-defined penalty is available but should not be interpreted as conventional BIC.

High-dimensional GMM with full covariance matrices and no PCA is disabled to reduce numerical instability and overfitting.

For both clustering methods, cluster identifiers are renumbered in ascending order of mean experimental hardness to facilitate interpretation.

**Cluster numbers represent data-driven groups and are not automatically equivalent to microstructural phases.**

### 7.3. Available scripts and workflow

| Script | Purpose |
|---|---|
| `clustering_utils.py` | Shared preprocessing, test matching, feature construction, PCA, cluster statistics, and output generation |
| `kmeans_PCA.py` | K-means clustering using the selected feature configuration |
| `GMM_PCA.py` | Gaussian Mixture Model clustering, including optional PCA and model-selection analysis |
| `plot_cluster_curves.py` | Visualization of hardness, stiffness, and S²/P curves grouped by cluster assignment |

The clustering workflow consists of data matching and preprocessing, feature construction, cluster fitting, statistical analysis, and visualization.

Feature selection, PCA usage, number of clusters, and other parameters can be configured in the corresponding clustering scripts.

`plot_cluster_curves.py` can be used after clustering to visualize the curves associated with an existing experiment, including normalized representations.

### 7.4. Clustering outputs

Results are written under:

```text
Outputs/Clustering/Map-E/
├── GMM/
│   └── <configuration>/      for example H_only, HE_only, curves_HE_PCA
└── KMeans/
    └── <configuration>/      for example H_only, HE_only, curves_HE_PCA, curves_HE_no_PCA
```

Depending on the selected configuration, the output directories contain cluster assignments, cluster statistics, spatial maps, hardness–modulus scatter plots, PCA explained variance, experiment configurations, and clustering-based curve visualizations.

`Outputs/Clustering/` is not deposited on Zenodo. The cluster classes used in the article are the `kmeans_class`, `gmm_class` and `gmm_pWC` columns of `Data/Map-E_per_indent_SEM_registration.csv`; the default configuration reproduces `kmeans_class` and `gmm_class` exactly.

### 7.5. Interpretation and limitations

Unsupervised clusters describe similarities in the selected mechanical features and do not necessarily correspond one-to-one with distinct microstructural phases.

Clustering outcomes depend on preprocessing, feature scaling, scalar weighting, PCA dimensionality, and the specified number of clusters.

The H and E values are the depth-averaged values exported by the instrument software: the means of the CSM hardness and modulus over the loading segment from 40 nm contact depth to peak load, **not averages of the curves over the 20–100 nm interval**. `MODULUS` is the sample elastic modulus (ν = 0.3) rather than the reduced modulus. Earlier clustering implementations used reduced modulus, so results that include E are not strictly identical to those earlier analyses.

Comparing `curves_HE_PCA` with `HE_only` changes both feature content and dimensionality reduction; therefore, it does not isolate the effect of PCA. The weighting of H and E should also be evaluated to determine whether scalar properties dominate the influence of curve shape.

The four-cluster and combined-feature configurations are additional exploratory settings and are not used in the article.

## 8. Generated outputs

Generated artifacts are organized separately from the source code under `Outputs/`. The Zenodo deposit contains:

```text
Outputs/
├── RF/
│   ├── trained_models/              pca_hard.pkl, pca_stiff.pkl, random_forest_model.pkl
│   ├── test_set_results/            train_split.csv, test_split.csv, test_results.xlsx,
│   │                                test_uncertainty.xlsx
│   ├── map_E_predictions/           new_predictions_Map-E_RF.xlsx
│   └── interpretability_outputs/    hardness_evr.txt, hardness_loadings.txt, stiffness_evr.txt,
│                                    stiffness_loadings.txt, pca_variance.xlsx,
│                                    pca_variance_full.xlsx, shap_pca_results.json
├── CNN/
│   ├── trained_models/              Hardmetal-resnet34_custom-2curves.pth, training_log.xlsx
│   ├── test_set_results/            train_split.csv, test_split.csv,
│   │                                test216_predictions_calibration.csv, calibration_test216.json
│   └── map_E_predictions/           Results_mapE_MC_T35_seed0.csv, filter_stability.json,
│                                    threshold_grid.csv
├── Validation/
│   ├── 01_test_and_mapE_metrics/
│   ├── 02_rf_robustness/
│   ├── 03_rf_preprocessing_sensitivity/
│   ├── 04_cnn_stored_model/         (cache/ is not deposited; s01 and s03 regenerate it)
│   ├── 05_scalar_baselines_and_acquisition/
│   ├── 06_fib_array/
│   └── 07_sem_registration/
└── Map-E_summary_all_methods.csv    same content as Data/Map-E_per_indent_SEM_registration.csv
```

| Directory | Main contents |
|---|---|
| `Outputs/RF/trained_models/` | Trained Random Forest and PCA transformations |
| `Outputs/RF/test_set_results/` | Model evaluation results and dataset partitions |
| `Outputs/RF/map_E_predictions/` | Independent-map predictions |
| `Outputs/RF/interpretability_outputs/` | PCA explained variance, loadings, and SHAP results |
| `Outputs/CNN/trained_models/` | Trained ResNet34 checkpoint and per-epoch training log |
| `Outputs/CNN/test_set_results/` | Dataset partitions, test-partition predictions, and calibration results |
| `Outputs/CNN/map_E_predictions/` | Independent-map Monte Carlo dropout predictions and uncertainty-filter results |
| `Outputs/Validation/` | JSON and CSV results of the scripts in `Validation/` |

Folders written by the pipelines but not deposited (`Outputs/CNN/generated_images/`, `Outputs/Clustering/`) are regenerated by the corresponding scripts.

The complete collection of deposited results and trained models is distributed through **[Zenodo](https://doi.org/10.5281/zenodo.20815181)**.

The GitHub repository maintains the corresponding source code and analysis workflows, allowing the results to be reproduced or extended without storing large experimental and generated files in version control.

## 9. Reproducibility and methodological considerations

The workflows were developed and evaluated using the experimental conditions and preprocessing procedures described in the associated article.

**Supervised classification:** The RF and CNN approaches use representative WC- and binder-dominated responses for training. Their predictions describe similarity to the learned mechanical responses rather than directly measured phase fractions.

**Independent evaluation:** Map E was excluded from supervised model training and label selection. The 216 CNN test curves were monitored at each epoch, but the final-epoch weights (epoch 25) were used and no checkpoint was selected on them.

**Uncertainty:** The RF and CNN workflows provide uncertainty-related estimates through different methods. The RF tree-subset dispersion is fixed by the vote fraction and adds no information beyond the probability. For the CNN, Monte Carlo dropout (T = 35, seed 0) gives predictive entropy and mutual information, which rank the indents almost identically in this network (Spearman 0.99); the Map E filter retains indents with mutual information below 0.001. These quantities reflect model behavior and should not be interpreted as direct measurements of physical heterogeneity.

**Microstructural interpretation:** Nanoindentation samples a depth-dependent interaction volume, whereas SEM provides information about the observed surface. Agreement with surface microstructure is useful but cannot independently establish the subsurface composition sampled by each indentation.

**Reproducibility:** Exact results depend on preprocessing settings, dataset selection and partitions, model parameters, software versions, and trained checkpoints. With the pinned stack, the RF training reproduces the stored forest and its probabilities exactly. Retraining the CNN on a GPU is not bit-reproducible; the stored network and the deposited Monte Carlo results are reproduced exactly by `Validation/04_cnn_stored_model/`.

## 10. Validation

The `Validation/` folder contains the scripts that recompute the main values reported in the article and its Supplementary Information from the deposited `Data/` and `Outputs/`. Each unit has its own `README.md` listing every script, what it computes, its article location, and its runtime; `Validation/README.md` is the index.

The scripts use repository-relative paths (`ROOT` is the repository root) and need `Data/` and `Outputs/` from Zenodo unpacked at the repository root. They can be run from any directory, for example:

```text
python Validation/01_test_and_mapE_metrics/test_metrics.py
```

Results are written to `Outputs/Validation/<unit>/`. The feature caches in `Outputs/Validation/04_cnn_stored_model/cache/` are not deposited; `s01` and `s03` of that unit regenerate them.

| Unit | What it reproduces | Article / SI location | Environment | Runtime |
|---|---|---|---|---|
| `01_test_and_mapE_metrics` | Test-partition metrics of the stored RF and CNN with bootstrap intervals and ECE; Map E ROC-AUC against the SEM phase with DeLong tests; clear-phase agreement; RF/CNN agreement; hardness-threshold comparison | Sections 4.2, 4.3, 4.5, 5; Table 3; Figure 5f; Supplementary Sections 3, 4, 6, 10; Supplementary Table 1 | `requirements.txt`, CPU | about 10 min |
| `02_rf_robustness` | RF retraining and seed variation, leave-one-condition-out and leave-one-map-out, feature redundancy, physical descriptors, SHAP on the PCA scores, compute time | Section 4.4.1; Figure 6; Table 3; Methods 3.2.2; Supplementary Sections 4, 7, 9; Supplementary Tables 2, 4 | `requirements.txt`, CPU | about 12 min |
| `03_rf_preprocessing_sensitivity` | RF sensitivity to smoothing, pop-in residuals, row-band blocked cross-validation, acquisition order and area-function error; hardest curves of Map E | Methods 3.1; Discussion (Section 5); Supplementary Sections 4, 8, 15; Supplementary Table 3 (RF columns) | `requirements.txt`, CPU | about 14 min |
| `04_cnn_stored_model` | Stored CNN: inference window and features, test partition and calibration, Monte Carlo dropout on Map E, uncertainty filter and threshold grid, GASF resizing, area-function error; retrained network (`s08`) and CNN leave-one-condition-out (`s09`) | Methods 3.1, 3.2.1; Section 4.3; Figures 5e, 7d; Supplementary Sections 2, 3, 7, 8, 10, 12; Supplementary Tables 1, 2, 3, 6 | `requirements.txt` + `requirements-cuda.txt` (PyTorch 2.6.0, CUDA 12.4); the deposited results were computed with scikit-learn 1.9.1 and NumPy 2.5.4; GPU for `s01`, `s07`, `s08`, `s09` | about 25 min for `s01` to `s07`; `s08` about 15 min (NVIDIA T1000) |
| `05_scalar_baselines_and_acquisition` | Acquisition parameters of maps A–E, definition of the depth-averaged hardness, scalar segmentations of Map E (k-means, GMM, skew-normal, logistic) and their Table 3 rows | Section 2; Sections 4.1, 4.5, 5; Figures 3, 8a; Table 3; Supplementary Sections 4, 5, 6, 7, 8, 11; Supplementary Table 1; Supplementary Fig. 8 | `requirements.txt`, CPU | about 2 min |
| `06_fib_array` | 5 × 5 FIB-sectioned array: hardness and WC-fraction correlations, RF probability on the KLA curves, depth-band WC fractions from the FIB images, surface-WC subgroup | Supplementary Section 13; Supplementary Tables 7, 8; Discussion | `requirements.txt`, CPU | under 1 min |
| `07_sem_registration` | Independent registration of the Map E micrograph to the indent grid and per-indent WC area fraction; consistency of the deposited fractions with the stated definition | Methods Section 3.3 | `requirements.txt`, CPU | under 1 min |

**What is not reproduced exactly**

- Three lower bounds of the PCA-RF test-partition intervals in Supplementary Table 1 differ in the last digit from `01_test_and_mapE_metrics/test_metrics.py` (balanced accuracy 90.3 printed, 90.1 recomputed; F1 0.914 and 0.913; ROC-AUC 0.984 and 0.983, also quoted in Supplementary Table 4). The printed intervals come from an earlier bootstrap run whose script is not preserved; the difference is within the Monte Carlo error of a 5000-resample interval. Point values and the other bounds are identical.
- The CNN bootstrap intervals of Supplementary Table 1 come from the training-image (matplotlib) rendering of the 216 test curves, reproduced by `04_cnn_stored_model/s02_test216_and_calibration.py`. `01_test_and_mapE_metrics/test_metrics.py` uses the deposited probabilities of the direct rendering, whose ROC-AUC and Brier lower bounds are 0.001 lower (0.974 and 0.011); point values are identical.

- The retrained-network comparison (Supplementary Section 10, `04_cnn_stored_model/s08`) and the CNN leave-one-condition-out (Supplementary Section 7, network rows of Supplementary Table 2, `s09`) are GPU trainings and are not bit-reproducible. Three reruns of `s08` gave ROC-AUC 0.810 to 0.833, 35 to 42% retained, and r 0.91 to 0.94. `s09` was not rerun for this deposit.
- The compute times of Table 3 depend on the hardware.
- SEM registration: `07_sem_registration/sem_registration_mapE.py` is an independent reimplementation. The deposited per-indent `wc_fraction` comes from the original registration (agreement r = 0.954, 93.9% same phase); `deposited_fraction_consistency.py` checks the deposited values against the stated definition.
- The surface and sub-surface WC fractions of the Index sheet of the FIB workbook are input data from a manual classification and are not recomputed.
- Supplementary Section 5 reports 82 indents that differ between the three-component GMM and the three-cluster k-means map; the refitted three-component GMM gives 83, because the partition array drawn in Figure 8a is not deposited.
- Not covered by a deposited script: the PCA-Random Forest retrained over the window of the network and the forests grown with 21 other seeds (Section 4.5; Supplementary Section 6, post-hoc row of Supplementary Table 1), the cross-condition hardness comparison and the thinning and noise augmentation of Supplementary Section 7, the impression-area check of Supplementary Section 8 and the reliability against the micrograph of Supplementary Section 14 (Supplementary Fig. 10).


## 11. Reference and citation

**Associated article**

Ortiz-Membrado, L., Rossi, E., Trost, C. O. W., Phani, P. S., and Jiménez-Piqué, E.

*Machine-learning approaches for analysis of multidimensional nanoindentation data.*

*Materials & Design* (accepted for publication).

**Data, trained models, and results**

[Zenodo repository](https://doi.org/10.5281/zenodo.20815181)

DOI: `10.5281/zenodo.20815181`

Please cite the associated article and the Zenodo record when using the datasets, code, or trained models in scientific work.

**License**

Code: MIT License (`LICENSE`). Data on Zenodo: CC BY 4.0.
