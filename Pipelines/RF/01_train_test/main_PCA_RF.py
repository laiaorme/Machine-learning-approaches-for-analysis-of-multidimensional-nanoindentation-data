
"""
Train and evaluate a PCA–Random Forest classifier using depth-dependent
nanoindentation hardness and stiffness curves.

Loads labeled curves, trains separate PCA models and a Random Forest,
and saves predictions, performance metrics, uncertainty estimates,
and features for subsequent interpretation.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# ------------------------------------------------------------
# Project paths
# ------------------------------------------------------------

SCRIPT_DIR = Path(__file__).resolve().parent
RF_DIR = SCRIPT_DIR.parent
PIPELINES_DIR = RF_DIR.parent
PROJECT_ROOT = PIPELINES_DIR.parent

# Import shared functions from the RF workflow directory.
if str(RF_DIR) not in sys.path:
    sys.path.insert(0, str(RF_DIR))

from functions import (
    load_labels,
    get_test_filepath,
    process_test_file,
    downsample_equispaced,
    balanced_train_test_split,
    train_separate_pcas_and_rf,
    save_model,
    save_pca_explained_variance,
    save_rf_metrics_report,
    rf_tree_mc_proba,
    save_test_results,
    build_depth_axis_nm,
    save_pca_loadings_txt,
    save_explained_variance_txt,
)

# ------------------------------------------------------------
# User configuration
# ------------------------------------------------------------

excel_path = PROJECT_ROOT / "Data" / "training_labels.xlsx"
data_base = PROJECT_ROOT / "Data"

RF_OUTPUT_DIR = PROJECT_ROOT / "Outputs" / "RF"
MODELS_DIR = RF_OUTPUT_DIR / "trained_models"
TEST_RESULTS_DIR = RF_OUTPUT_DIR / "test_set_results"
INTERPRETABILITY_DIR = RF_OUTPUT_DIR / "interpretability_outputs"

for directory in (MODELS_DIR, TEST_RESULTS_DIR, INTERPRETABILITY_DIR):
    directory.mkdir(parents=True, exist_ok=True)

DEPTH_MIN_NM = 20.0
DEPTH_MAX_NM = 100.0

N_COMPONENTS_STIFF = 10
N_COMPONENTS_HARD = 10

N_PASSES_UNCERTAINTY = 300
FRAC_TREES_UNCERTAINTY = 0.6
RANDOM_STATE = 42

# ------------------------------------------------------------
# Load labels
# ------------------------------------------------------------

test_names, labels = load_labels(excel_path)
test_names = [str(n).strip() for n in test_names]

print(f"Total samples (from Excel): {len(labels)}")
print(f"Class 0: {labels.count(0)}, Class 1: {labels.count(1)}")

# ------------------------------------------------------------
# Read and preprocess curves
# ------------------------------------------------------------

curves_stiff_raw, curves_hard_raw = [], []
valid_names, valid_labels = [], []

for k, (test_name, label) in enumerate(zip(test_names, labels)):
    try:
        path = get_test_filepath(data_base, test_name)
        res = process_test_file(
            path,
            depth_min_nm=DEPTH_MIN_NM,
            depth_max_nm=DEPTH_MAX_NM,
            debug=(k < 2),
        )

        if res is None:
            continue

        stiff, hard = res
        if len(stiff) >= 5 and len(hard) >= 5:
            curves_stiff_raw.append(stiff)
            curves_hard_raw.append(hard)
            valid_names.append(test_name)
            valid_labels.append(label)

    except Exception as e:
        print(f"Skipping {test_name}: {e}")

print(f"Processed valid samples: {len(valid_names)}")
if not valid_names:
    raise RuntimeError("No valid samples after reading and filtering curves.")

# ------------------------------------------------------------
# Choose the shortest curve length as the common target length
# ------------------------------------------------------------

stiff_lengths = [len(s) for s in curves_stiff_raw]
hard_lengths = [len(h) for h in curves_hard_raw]

min_stiff = min(stiff_lengths)
argmin_stiff = int(np.argmin(stiff_lengths))
min_hard = min(hard_lengths)
argmin_hard = int(np.argmin(hard_lengths))

if min_stiff <= min_hard:
    target_len = min_stiff
    chosen_type = "stiffness"
    chosen_idx = argmin_stiff
else:
    target_len = min_hard
    chosen_type = "hardness"
    chosen_idx = argmin_hard

chosen_name = valid_names[chosen_idx]
chosen_label = valid_labels[chosen_idx]

print(
    f"Min lengths -> stiffness: {min_stiff} "
    f"(test {valid_names[argmin_stiff]}, label {valid_labels[argmin_stiff]}) | "
    f"hardness: {min_hard} "
    f"(test {valid_names[argmin_hard]}, label {valid_labels[argmin_hard]})"
)
print(
    f"Chosen target length (points per curve): {target_len} | "
    f"dictated by: {chosen_type} of test {chosen_name} (label {chosen_label})"
)

# ------------------------------------------------------------
# Downsample all curves to the common length (no upsampling)
# ------------------------------------------------------------

X_stiff = np.vstack([downsample_equispaced(s, target_len) for s in curves_stiff_raw])
X_hard = np.vstack([downsample_equispaced(h, target_len) for h in curves_hard_raw])
y = valid_labels

print(f"Final matrices -> X_stiff: {X_stiff.shape}, X_hard: {X_hard.shape}")

# ------------------------------------------------------------
# Balanced train/test split
# ------------------------------------------------------------

idx_train, y_train, names_train, idx_test, y_test, names_test = balanced_train_test_split(
    list(range(len(y))), y, valid_names, test_ratio=0.2
)

X_stiff_train, X_stiff_test = X_stiff[idx_train], X_stiff[idx_test]
X_hard_train, X_hard_test = X_hard[idx_train], X_hard[idx_test]

print(
    f"Training samples: {len(idx_train)} "
    f"(Class 0: {y_train.count(0)}, Class 1: {y_train.count(1)})"
)
print(
    f"Testing samples: {len(idx_test)} "
    f"(Class 0: {y_test.count(0)}, Class 1: {y_test.count(1)})"
)

# ------------------------------------------------------------
# Save reproducibility metadata
# ------------------------------------------------------------

training_config = {
    "depth_min_nm": DEPTH_MIN_NM,
    "depth_max_nm": DEPTH_MAX_NM,
    "n_components_stiff": N_COMPONENTS_STIFF,
    "n_components_hard": N_COMPONENTS_HARD,
    "test_ratio": 0.2,
    "uncertainty_passes": N_PASSES_UNCERTAINTY,
    "uncertainty_tree_fraction": FRAC_TREES_UNCERTAINTY,
    "random_state_uncertainty": RANDOM_STATE,
    "target_len": int(target_len),
}

with (TEST_RESULTS_DIR / "training_config.json").open("w", encoding="utf-8") as f:
    json.dump(training_config, f, indent=4)

pd.DataFrame({"test_name": names_train, "label": y_train}).to_csv(
    TEST_RESULTS_DIR / "train_split.csv", index=False
)
pd.DataFrame({"test_name": names_test, "label": y_test}).to_csv(
    TEST_RESULTS_DIR / "test_split.csv", index=False
)

# ------------------------------------------------------------
# Train PCA models and Random Forest
# ------------------------------------------------------------

clf, pca_stiff, pca_hard, X_train_feat = train_separate_pcas_and_rf(
    X_stiff_train,
    X_hard_train,
    y_train,
    n_components_stiff=N_COMPONENTS_STIFF,
    n_components_hard=N_COMPONENTS_HARD,
)

# ------------------------------------------------------------
# Save trained models and PCA explained variance
# ------------------------------------------------------------

save_model(clf, pca_stiff, pca_hard, MODELS_DIR)

save_pca_explained_variance(
    pca_stiff,
    pca_hard,
    INTERPRETABILITY_DIR / "pca_variance.xlsx"
)

# ------------------------------------------------------------
# Build feature matrices from PCA scores
# ------------------------------------------------------------

X_stiff_train_pca = pca_stiff.transform(X_stiff_train)
X_hard_train_pca = pca_hard.transform(X_hard_train)
X_train_feat = np.hstack([X_stiff_train_pca, X_hard_train_pca])

X_stiff_test_pca = pca_stiff.transform(X_stiff_test)
X_hard_test_pca = pca_hard.transform(X_hard_test)
X_test_feat = np.hstack([X_stiff_test_pca, X_hard_test_pca])

# ------------------------------------------------------------
# Train and test predictions
# ------------------------------------------------------------

y_pred_train = clf.predict(X_train_feat)
y_proba_train = clf.predict_proba(X_train_feat)

y_pred_test = clf.predict(X_test_feat)
y_proba_test = clf.predict_proba(X_test_feat)

# ------------------------------------------------------------
# Save performance metrics
# ------------------------------------------------------------

save_rf_metrics_report(
    y_train=y_train,
    y_pred_train=y_pred_train,
    y_proba_train=y_proba_train,
    y_test=y_test,
    y_pred_test=y_pred_test,
    y_proba_test=y_proba_test,
    output_path=TEST_RESULTS_DIR / "rf_metrics_report.xlsx",
    positive_class_index=1,
)

print("Saved RF metrics report: rf_metrics_report.xlsx")

# ------------------------------------------------------------
# Prediction variability from Random Forest tree resampling
# ------------------------------------------------------------

mean_p, std_p, ent, p05, p95 = rf_tree_mc_proba(
    clf,
    X_test_feat,
    n_passes=N_PASSES_UNCERTAINTY,
    frac_trees=FRAC_TREES_UNCERTAINTY,
    random_state=RANDOM_STATE,
)

df_unc = pd.DataFrame({
    "test_name": names_test,
    "true_label": y_test,
    "pred_label_mc": np.argmax(mean_p, axis=1),
    "p_class0_mean": mean_p[:, 0],
    "p_class1_mean": mean_p[:, 1],
    "p_class1_std": std_p[:, 1],
    "entropy": ent,
    "p_class1_p05": p05[:, 1],
    "p_class1_p95": p95[:, 1],
    "interval_width_class1": p95[:, 1] - p05[:, 1],
})

df_unc.to_excel(TEST_RESULTS_DIR / "test_uncertainty.xlsx", index=False)
print("Saved uncertainty file: test_uncertainty.xlsx")

# ------------------------------------------------------------
# Save per-sample test results
# ------------------------------------------------------------

save_test_results(
    names_test,
    y_test,
    y_pred_test,
    y_proba_test,
    TEST_RESULTS_DIR / "test_results.xlsx",
)

print("Saved per-sample test results: test_results.xlsx")

# ------------------------------------------------------------
# Save PCA features and labels for SHAP analysis
# ------------------------------------------------------------

feat_names = (
    [f"Stiff_PC{i}" for i in range(1, N_COMPONENTS_STIFF + 1)]
    + [f"Hard_PC{i}" for i in range(1, N_COMPONENTS_HARD + 1)]
)

pd.DataFrame(X_train_feat, columns=feat_names).to_csv(
    TEST_RESULTS_DIR / "X_train_feat.csv", index=False
)

pd.DataFrame(y_train, columns=["y"]).to_csv(
    TEST_RESULTS_DIR / "y_train.csv", index=False
)

pd.DataFrame(X_test_feat, columns=feat_names).to_csv(
    TEST_RESULTS_DIR / "X_test_feat.csv", index=False
)

pd.DataFrame(y_test, columns=["y"]).to_csv(
    TEST_RESULTS_DIR / "y_test.csv", index=False
)

print("Saved PCA feature matrices for SHAP analysis.")

# ------------------------------------------------------------
# Save depth-resolved PCA loadings and explained variance
# ------------------------------------------------------------

depth_axis = build_depth_axis_nm(DEPTH_MIN_NM, DEPTH_MAX_NM, target_len)

save_pca_loadings_txt(
    pca_stiff,
    depth_axis,
    INTERPRETABILITY_DIR / "stiffness_loadings.txt"
)

save_explained_variance_txt(
    pca_stiff,
    INTERPRETABILITY_DIR / "stiffness_evr.txt"
)

save_pca_loadings_txt(
    pca_hard,
    depth_axis,
    INTERPRETABILITY_DIR / "hardness_loadings.txt"
)

save_explained_variance_txt(
    pca_hard,
    INTERPRETABILITY_DIR / "hardness_evr.txt"
)

print(
    "Saved TXT: stiffness_loadings.txt, stiffness_evr.txt, "
    "hardness_loadings.txt, hardness_evr.txt"
)

# ------------------------------------------------------------
# Print test predictions
# ------------------------------------------------------------

for name, true, pred, proba in zip(names_test, y_test, y_pred_test, y_proba_test):
    confidence = float(np.max(proba))
    print(f"{name} - True: {true}, Predicted: {pred}, Confidence: {confidence:.2f}")
