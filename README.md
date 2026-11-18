# Machine-learning approaches for analysis of multidimensional nanoindentation data

This repository provides Python workflows for the analysis and classification of depth-dependent nanoindentation measurements, developed using experimental data from WC–Co cemented carbides.

The project explores how the evolution of hardness and contact stiffness with indentation depth can provide information beyond conventional analyses based on individual mechanical properties.

Three complementary approaches are implemented:

- **PCA–Random Forest (RF):** Supervised classification using principal-component representations of hardness and stiffness curves.
- **GASF–ResNet34 (CNN):** Supervised classification using Gramian Angular Summation Field images generated from the same curves.
- **Unsupervised clustering:** K-means and Gaussian Mixture Models (GMM) applied to experimental mechanical properties and depth-dependent curve features.

The supervised workflows were developed for the research presented in *Machine-learning approaches for analysis of multidimensional nanoindentation data* by Ortiz-Membrado et al., submitted to *Materials & Design*. The repository also includes additional exploratory clustering configurations.

The code can be used to **reproduce the original analyses, train new models using compatible experimental data, or apply the provided pretrained models to new nanoindentation measurements**.

Experimental datasets, training labels, generated images, trained models, and supporting results are available on **[Zenodo (DOI: 10.5281/zenodo.20815181)](https://doi.org/10.5281/zenodo.20815181)**.

---

## 1. Repository structure

The repository separates experimental data, analysis pipelines, and generated results.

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
│       └── Plot_cluster_curves.py
│
├── Outputs/
│   ├── RF/
│   ├── CNN/
│   └── Clustering/
│
├── README.md
├── requirements.txt
└── requirements-cuda.txt
```

The main directories have the following purposes:

| Directory | Description |
|---|---|
| `Data/` | Experimental nanoindentation measurements, training labels, and extracted properties |
| `Pipelines/RF/` | PCA–Random Forest training, prediction, and interpretability |
| `Pipelines/CNN/` | GASF image generation, ResNet34 training, and evaluation |
| `Pipelines/Clustering/` | Unsupervised K-means and GMM analysis |
| `Outputs/` | Trained models, predictions, evaluation results, and generated figures |

**The experimental data and generated outputs are not stored directly on GitHub.** The corresponding `Data/` and `Outputs/` contents must be downloaded from Zenodo or regenerated using the provided scripts.

The extraction utility `Extract-slice-results.py` is retained in `Data/` as part of the source code.

## 2. Experimental data and Zenodo

**Data repository:** https://doi.org/10.5281/zenodo.20815181

### Experimental dataset

The workflows were developed using nanoindentation measurements acquired on WC–20Co cemented carbides with a FemtoTools FT-NMT04 nanoindenter operating in continuous stiffness measurement (CSM) mode.

Five indentation maps (A–E), each containing 625 indentations, were acquired under two experimental configurations.

- **Maps A–B:** 1 µm indentation spacing, with a maximum depth of 100 nm.
- **Maps C–E:** 2 µm indentation spacing, with a maximum depth of 150 nm.

Maps A–D were used to construct the supervised training and test datasets. Map E was excluded from supervised model development and reserved for independent evaluation.

The supervised dataset contains **1,078 manually reviewed indentation curves**, with the following labels:

| Class | Mechanical response | Samples |
|---|---|---:|
| `0` | Binder-dominated | 490 |
| `1` | WC-dominated | 588 |

Ambiguous and transitional curves were excluded from supervised training. Both classification workflows use hardness and contact stiffness curves. The PCA–Random Forest reads the **20–100 nm** contact-depth interval; the CNN reads **every point above 10 nm** contact depth, over the complete loading segment, which is the window the published network was trained on.

### Data organization

The data available on Zenodo should be placed in the corresponding repository directories, preserving the original folder structure.

The expected experimental inputs include:

```text
Data/
├── Map-A/
├── Map-B/
├── Map-C/
├── Map-D/
├── Map-E/
├── Extract-slice-results.py
├── Results_2025-03-11,13h03m03s.txt
├── slice_mapE.txt
└── training_labels.xlsx
```

- **`Map-A/` to `Map-E/`:** Individual FemtoTools TXT files containing depth-dependent nanoindentation measurements.
- **`training_labels.xlsx`:** Selected indentation tests and manually validated class assignments used for supervised learning.
- **`Results_2025-03-11,13h03m03s.txt`:** Instrument-exported summary of indentation measurements.
- **`slice_mapE.txt`:** Extracted experimental properties and spatial coordinates for Map E.

Generated GASF images, trained models, and prediction results are provided separately under `Outputs/`.

The Zenodo repository also contains SEM images of the indentation regions, including labeled images for correlating indentation positions with the observed microstructure.

### Nanoindentation results extraction (optional)

`Data/Extract-slice-results.py` is a preprocessing utility used to extract selected measurements from the original FemtoTools summary export.

The script identifies the indentation array and test number from the `Identifier/Index` field, selects the specified array (currently array 17, corresponding to Map E), and calculates the sample elastic modulus from the exported reduced modulus using the selected sample Poisson's ratio and diamond indenter properties.

The resulting `slice_mapE.txt` contains:

`TestID`, `X`, `Y`, `DEPTH`, `STIFFNESS`, `HARDNESS`, `MODULUS`

**This processed file is already provided on Zenodo.** The extraction script is included for transparency and for regenerating the extracted measurements or processing other indentation arrays.

The script requires access to the original export from its working directory.

**Important:** This utility extracts summary measurements, not complete load–displacement or CSM curves. The original summary export does not contain a `LOAD` column. The output fields `DEPTH` and `STIFFNESS` originate from `Contact Point [um]` and `stiffness [-]`, respectively; their physical interpretation and units should be verified before use.

## 3. Requirements and computational environment

The workflows are implemented in Python. The published results were reproduced with **Python 3.12**, **scikit-learn 1.5.0** and **NumPy 1.26.4**; the trained Random Forest is reproduced exactly with these versions, and the versions of the other libraries are pinned in `requirements.txt`.

Dependencies are organized into two files:

| File | Purpose |
|---|---|
| `requirements.txt` | General Python dependencies for data processing, machine learning, and visualization |
| `requirements-cuda.txt` | CUDA-enabled PyTorch installation requirements for GPU acceleration |

The PCA–Random Forest and clustering workflows can be executed on CPU.

The CNN supports NVIDIA CUDA acceleration, which is recommended for model training but is not required for CPU-based inference.

The CNN development environment has also been tested using PyTorch 2.11.0 with CUDA 13.0 on an NVIDIA RTX PRO 500 GPU.

Compatibility with other Python, PyTorch, and CUDA versions may require adjustments.

## 4. Using the workflows

The three pipelines are independent and can be used separately according to the analysis required.

### Reproducing the original analyses

The experimental datasets, generated images, trained models, and supporting results can be downloaded from Zenodo.

Each pipeline includes the scripts required for data preparation, model training or fitting, evaluation, and visualization.

Previously generated datasets and trained models can be reused without repeating the corresponding preparation or training stages.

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

Hardness and contact stiffness curves are preprocessed and normalized independently. Principal Component Analysis is applied separately to each signal, and the resulting PCA scores are concatenated to train a binary Random Forest classifier.

The resulting model provides class probabilities and uncertainty estimates for individual indentation measurements.

### 5.1. Training and evaluation

Location: `Pipelines/RF/01_train_test/`

| Script | Purpose |
|---|---|
| `PCA_EVR.py` | Examines explained variance to support the selection of PCA components |
| `main_PCA_RF.py` | Preprocesses labeled curves, trains the PCA–RF classifier, and evaluates its performance |

The training workflow follows these stages:

1. Load the labeled indentation curves.
2. Apply depth filtering, smoothing, and normalization.
3. Fit separate PCA transformations to hardness and stiffness using the training subset.
4. Combine the PCA features and train the Random Forest.
5. Evaluate the classifier on the held-out test subset.

The trained models, dataset partitions, and evaluation results are stored under `Outputs/RF/`.

### 5.2. Prediction on an independent map

Location: `Pipelines/RF/02_predict_new_map/`

| Script | Purpose |
|---|---|
| `predict_new.py` | Applies the trained PCA and Random Forest models to new indentation curves |
| `confidence_curves.py` | Visualizes hardness and stiffness curves according to predicted probabilities or uncertainty |
| `scatter_confidence.py` | Generates scatter plots relating classification results and confidence metrics |

The prediction workflow uses the fitted PCA transformations and Random Forest classifier to generate class probabilities for new indentation measurements.

Map E is the default independent evaluation dataset.

### 5.3. Model interpretability

Location: `Pipelines/RF/03_interpretability/`

| Script | Purpose |
|---|---|
| `plot_pcloading.py` | Visualizes depth-dependent PCA loading profiles |
| `plot_uncertainty.py` | Examines prediction entropy and tree-subset variability |
| `SHAP_analysis.ipynb` | Uses SHAP to interpret the contribution of PCA features to model predictions |

PCA loadings help identify which depth regions contribute to the extracted features, while SHAP analysis evaluates their influence on the Random Forest predictions.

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

The preprocessing procedure includes depth filtering, Savitzky–Golay smoothing, normalization, and GASF transformation. The depth window is every point above 10 nm contact depth, over the complete loading segment (`DEPTH_WINDOWS` in the script); images generated with another window do not match the trained network, and the inference script `03_ResNet_testing/main.py` uses the same window.

Each indentation test generates two images, one for hardness and one for stiffness, which are resized to 224 × 224 pixels for the ResNet34 architecture.

Generated images are organized by class under:

`Outputs/CNN/generated_images/Train_generated_images/`

**The generated training images are also available on Zenodo**, so image generation does not need to be repeated when using the provided dataset.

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

The training procedure uses the labeled indentation dataset with an 80/20 training/evaluation partition.

The CNN is trained using cross-entropy loss and the Adam optimizer. The exact optimization and dataset-splitting parameters are defined in the training scripts.

Training and evaluation outputs are stored under:

`Outputs/CNN/test_set_results/`

The trained network checkpoint is stored in:

`Outputs/CNN/trained_models/Hardmetal-resnet34_custom-2curves.pth`

### 6.3. Independent prediction and uncertainty

Location: `Pipelines/CNN/03_ResNet_testing/`

| Script | Purpose |
|---|---|
| `main.py` | Applies the trained CNN to independent indentation measurements and estimates prediction uncertainty |
| `apply_calibration.py` | Applies post-hoc probability calibration |
| `utils_ResNet_test.py` | Shared functions for model evaluation and inference |

The independent evaluation workflow applies the trained CNN to Map E and generates per-indent class probabilities.

Monte Carlo dropout is used to characterize prediction variability through repeated stochastic forward passes.

The resulting uncertainty metrics include predictive entropy and mutual information, providing complementary information about prediction ambiguity and model variability.

Predictions and calibration-related results are stored under:

`Outputs/CNN/map_E_predictions/`

### 6.4. Postprocessing and visualization

Location: `Pipelines/CNN/03_ResNet_testing/postprocessing/`

| Script | Purpose |
|---|---|
| `confidence_curves.py` | Visualizes depth-dependent curves according to predicted confidence or uncertainty |
| `map_MC_filter.py` | Filters map predictions using Monte Carlo uncertainty criteria |
| `mean_tendencies.py` | Analyzes representative mechanical response trends |
| `scatter_confidence.py` | Visualizes predicted probabilities and associated mechanical properties |
| `scatter_num_tests.py` | Supports visualization of selected indentation subsets |

These scripts provide additional interpretation and visualization of the independent-map predictions and are not required for training the CNN.

## 7. Unsupervised clustering

The clustering pipeline explores data-driven grouping of nanoindentation responses without requiring supervised phase labels.

The analysis is implemented using **K-means clustering and Gaussian Mixture Models (GMM)** and is applied to the independent WC–Co Map E dataset.

Unlike the supervised RF and CNN workflows, clustering identifies groups based on similarities in the selected features rather than learning predefined WC- and binder-dominated classes.

The analysis investigates how these groups relate to experimental hardness, elastic modulus, and depth-dependent mechanical response.

### 7.1. Input data and feature construction

Location: `Pipelines/Clustering/`

The pipeline uses:

- `Data/Map-E/`: Individual FemtoTools TXT files containing depth-dependent hardness and stiffness curves.
- `Data/slice_mapE.txt`: Test identifiers, spatial coordinates, experimental hardness (H), and sample elastic modulus (E).

Files are matched automatically by test number. Hardness and modulus values are converted from MPa to GPa when required.

The preprocessing consists of:

1. Selection of the 20–100 nm depth interval.
2. Rolling-median filtering and Savitzky–Golay smoothing.
3. Independent min–max normalization of hardness and stiffness curves.
4. Resampling to 169 depth points.
5. Standardization of the curve features and experimental H and E.

When scalar properties are combined with curve features, each standardized scalar is weighted by `sqrt(169)` to adjust its contribution relative to the curve vectors.

Three feature configurations are available:

| Configuration | Input features | PCA |
|---|---|---|
| `curves_HE_PCA` | Hardness and stiffness curves + H + E | 4 components |
| `curves_HE_no_PCA` | Same combined features | No |
| `HE_only` | Experimental hardness and elastic modulus | No |

In the combined PCA configuration, dimensionality reduction is performed **jointly on the standardized and weighted feature matrix**, rather than independently on hardness and stiffness.

### 7.2. Clustering algorithms

**K-means clustering**

Implemented in `kmeans_PCA.py`.

K-means partitions the measurements by minimizing within-cluster squared distances.

Default configuration:

- Number of clusters: 4
- Random state: 42
- Number of initializations (`n_init`): 20

All three feature configurations are supported.

**Gaussian Mixture Models**

Implemented in `GMM_PCA.py`.

GMM represents the data using a mixture of Gaussian distributions and estimates component membership probabilities.

Default configuration:

- Number of components: 4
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
| `Plot_cluster_curves.py` | Visualization of hardness, stiffness, and S²/P curves grouped by cluster assignment |

The clustering workflow consists of data matching and preprocessing, feature construction, cluster fitting, statistical analysis, and visualization.

Feature selection, PCA usage, number of clusters, and other parameters can be configured in the corresponding clustering scripts.

`Plot_cluster_curves.py` can be used after clustering to visualize the curves associated with an existing experiment, including normalized representations.

### 7.4. Clustering outputs

Results are organized under:

```text
Outputs/Clustering/Map-E/
├── GMM/
│   ├── curves_HE_PCA/
│   └── HE_only/
└── KMeans/
    ├── curves_HE_PCA/
    ├── curves_HE_no_PCA/
    └── HE_only/
```

Depending on the selected configuration, the output directories contain cluster assignments, cluster statistics, spatial maps, hardness–modulus scatter plots, PCA explained variance, experiment configurations, and clustering-based curve visualizations.

The detailed output files are documented in the corresponding Zenodo repository.

### 7.5. Interpretation and limitations

Unsupervised clusters describe similarities in the selected mechanical features and do not necessarily correspond one-to-one with distinct microstructural phases.

Clustering outcomes depend on preprocessing, feature scaling, scalar weighting, PCA dimensionality, and the specified number of clusters.

The experimental H and E values are instrument-exported properties, **not averages of the curves over the 20–100 nm interval**. In addition, `MODULUS` represents sample elastic modulus rather than reduced modulus. Earlier clustering implementations used reduced modulus, so the updated results are not strictly identical to those earlier analyses.

Comparing `curves_HE_PCA` with `HE_only` changes both feature content and dimensionality reduction; therefore, it does not isolate the effect of PCA. The weighting of H and E should also be evaluated to determine whether scalar properties dominate the influence of curve shape.

The newer four-cluster, combined-feature configurations are distinct from the conventional scalar clustering baselines discussed in the associated manuscript and should not be assumed to reproduce those analyses directly.

## 8. Generated outputs

Generated artifacts are organized separately from the source code under `Outputs/`.

| Directory | Main contents |
|---|---|
| `Outputs/RF/trained_models/` | Trained Random Forest and PCA transformations |
| `Outputs/RF/test_set_results/` | Model evaluation metrics and dataset partitions |
| `Outputs/RF/map_E_predictions/` | Independent-map predictions and visualizations |
| `Outputs/RF/interpretability_outputs/` | PCA explained variance, loadings, and interpretability results |
| `Outputs/CNN/generated_images/` | Generated GASF training images |
| `Outputs/CNN/trained_models/` | Trained ResNet34 checkpoint |
| `Outputs/CNN/test_set_results/` | Evaluation metrics, probabilities, and calibration results |
| `Outputs/CNN/map_E_predictions/` | Independent-map predictions and uncertainty visualizations |
| `Outputs/Clustering/` | Cluster assignments, statistics, maps, and diagnostic plots |

The complete collection of generated results and trained models is distributed through **[Zenodo](https://doi.org/10.5281/zenodo.20815181)**.

The GitHub repository maintains the corresponding source code and analysis workflows, allowing the results to be reproduced or extended without storing large experimental and generated files in version control.

## 9. Reproducibility and methodological considerations

The workflows were developed and evaluated using the experimental conditions and preprocessing procedures described in the associated manuscript.

**Supervised classification:** The RF and CNN approaches use representative WC- and binder-dominated responses for training. Their predictions describe similarity to the learned mechanical responses rather than directly measured phase fractions.

**Independent evaluation:** Map E was excluded from supervised model training and label selection. The CNN's evaluation subset is also assessed during training; if its metrics are used to select checkpoints or tune parameters, they should not be interpreted as results from an untouched final test set.

**Uncertainty:** The RF and CNN workflows provide uncertainty-related estimates through different methods, including tree-subset resampling and Monte Carlo dropout. These quantities reflect model behavior and should not be interpreted as direct measurements of physical heterogeneity.

**Microstructural interpretation:** Nanoindentation samples a depth-dependent interaction volume, whereas SEM provides information about the observed surface. Agreement with surface microstructure is useful but cannot independently establish the subsurface composition sampled by each indentation.

**Reproducibility:** Exact results depend on preprocessing settings, dataset selection and partitions, model parameters, software versions, and trained checkpoints. The supplied scripts and archived artifacts provide the basis for reproducing the analyses.

## 10. Reference and citation

**Associated manuscript**

Ortiz-Membrado, L., Rossi, E., Trost, C. O. W., Phani, P. S., and Jiménez-Piqué, E.

*Machine-learning approaches for analysis of multidimensional nanoindentation data.*

Manuscript submitted to *Materials & Design*.

**Data, trained models, and results**

[Zenodo repository](https://doi.org/10.5281/zenodo.20815181)

DOI: `10.5281/zenodo.20815181`

Please cite the associated publication, when available, and the Zenodo record when using the datasets, code, or trained models in scientific work.
