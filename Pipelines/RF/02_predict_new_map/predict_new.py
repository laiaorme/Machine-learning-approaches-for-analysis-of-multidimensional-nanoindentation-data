
"""
Classify nanoindentation curves from an independent map using
trained PCA and Random Forest models.

Predicts phase probabilities and estimates prediction variability
by resampling subsets of Random Forest trees.

Saves predictions and uncertainty metrics to an Excel file.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import joblib

# ------------------------------------------------------------
# Project paths
# ------------------------------------------------------------

SCRIPT_DIR = Path(__file__).resolve().parent
RF_DIR = SCRIPT_DIR.parent
PIPELINES_DIR = RF_DIR.parent
PROJECT_ROOT = PIPELINES_DIR.parent

# Import shared functions
if str(RF_DIR) not in sys.path:
    sys.path.insert(0, str(RF_DIR))

from functions import (
    process_test_file,
    downsample_equispaced,
    predict_with_models,
    rf_tree_mc_proba,
)

# ------------------------------------------------------------
# User config
# ------------------------------------------------------------

new_data_dir = PROJECT_ROOT / "Data" / "Map-E"

RF_OUTPUT_DIR = PROJECT_ROOT / "Outputs" / "RF"
MODELS_DIR = RF_OUTPUT_DIR / "trained_models"
PREDICTIONS_DIR = RF_OUTPUT_DIR / "map_E_predictions"

PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)

pred_xlsx_path = PREDICTIONS_DIR / "new_predictions_Map-E_RF.xlsx"

# Indentation depth range (nm)
DEPTH_MIN_NM = 20.0
DEPTH_MAX_NM = 100.0

# Random Forest tree resampling
MC_PASSES = 300
FRAC_TREES = 0.6
RANDOM_SEED = 42


# ------------------------------------------------------------
# Helper functions
# ------------------------------------------------------------

def get_test_id(file_path):
    """Extract the test ID from a FemtoTools filename."""
    return Path(file_path).stem.split("_")[-1]


def pad_to_length(x, target_len):
    """Pad short curves with their last value to match PCA input length."""

    x = np.asarray(x, dtype=float)
    n = len(x)

    if n == target_len:
        return x.astype(np.float32, copy=False)

    if n > target_len:
        return downsample_equispaced(x, target_len)

    last = x[-1] if n > 0 else 0.0
    pad = np.full(target_len - n, last, dtype=float)

    return np.concatenate([x, pad]).astype(np.float32)


def unknown_result(test_name, reason):
    """Create an output row for an invalid indentation curve."""

    return {
        "test_name": test_name,
        "predicted_label": "unknown",
        "prob_class_0": 0.0,
        "prob_class_1": 0.0,
        "confidence": 0.0,
        "pred_label_mc": "unknown",
        "p_class0_mean": 0.0,
        "p_class1_mean": 0.0,
        "p_class1_std": 0.0,
        "entropy": 0.0,
        "p_class1_p05": 0.0,
        "p_class1_p95": 0.0,
        "interval_width_class1": 0.0,
        "reason": reason,
    }


# ------------------------------------------------------------
# Main workflow
# ------------------------------------------------------------

def main():

    # --------------------------------------------------------
    # Load trained models
    # --------------------------------------------------------

    pca_stiff_path = MODELS_DIR / "pca_stiff.pkl"
    pca_hard_path = MODELS_DIR / "pca_hard.pkl"
    rf_path = MODELS_DIR / "random_forest_model.pkl"

    model_paths = [pca_stiff_path, pca_hard_path, rf_path]

    missing = [p for p in model_paths if not p.is_file()]

    if missing:
        raise FileNotFoundError(
            "Missing trained models:\n"
            + "\n".join(str(p) for p in missing)
        )

    pca_stiff = joblib.load(pca_stiff_path)
    pca_hard = joblib.load(pca_hard_path)
    clf = joblib.load(rf_path)

    # Expected input lengths for each PCA
    pca_in_stiff = int(pca_stiff.n_features_in_)
    pca_in_hard = int(pca_hard.n_features_in_)

    print(
        f"PCA input sizes -> stiffness: {pca_in_stiff}, "
        f"hardness: {pca_in_hard}"
    )

    if list(clf.classes_) != [0, 1]:
        raise ValueError("Expected RF classes [0, 1].")

    # --------------------------------------------------------
    # Discover experimental files
    # --------------------------------------------------------

    txt_files = sorted(new_data_dir.glob("*.txt"))

    if not txt_files:
        raise FileNotFoundError(
            f"No TXT files found in: {new_data_dir}"
        )

    print(f"Found {len(txt_files)} TXT files.")

    rows = []
    names_ok = []
    X_stiff_new = []
    X_hard_new = []

    # --------------------------------------------------------
    # Preprocess indentation curves
    # --------------------------------------------------------

    for i, file_path in enumerate(txt_files, start=1):

        test_name = Path(file_path).stem

        res = process_test_file(
            file_path,
            depth_min_nm=DEPTH_MIN_NM,
            depth_max_nm=DEPTH_MAX_NM,
            debug=(i <= 2),
        )

        if res is None:
            print(f"[UNKNOWN] {test_name}: preprocessing failed")
            rows.append(
                unknown_result(test_name, "preprocess_failed")
            )
            continue

        stiff_norm, hard_norm = res

        if min(len(stiff_norm), len(hard_norm)) < 5:
            print(f"[UNKNOWN] {test_name}: curve too short")
            rows.append(
                unknown_result(test_name, "too_short_after_filter")
            )
            continue

        # Match the input length expected by each fitted PCA
        stiff_resampled = pad_to_length(
            stiff_norm, pca_in_stiff
        )
        hard_resampled = pad_to_length(
            hard_norm, pca_in_hard
        )

        names_ok.append(test_name)
        X_stiff_new.append(stiff_resampled)
        X_hard_new.append(hard_resampled)

    # --------------------------------------------------------
    # Predict valid indentation curves
    # --------------------------------------------------------

    if names_ok:

        X_stiff_new = np.vstack(X_stiff_new)
        X_hard_new = np.vstack(X_hard_new)

        print(
            f"Prepared matrices -> "
            f"stiffness: {X_stiff_new.shape}, "
            f"hardness: {X_hard_new.shape}"
        )

        # Standard Random Forest predictions
        y_pred, y_proba = predict_with_models(
            clf,
            pca_stiff,
            pca_hard,
            X_stiff_new,
            X_hard_new,
        )

        prob_class_0 = y_proba[:, 0].astype(float)
        prob_class_1 = y_proba[:, 1].astype(float)
        confidences = np.max(y_proba, axis=1).astype(float)

        # PCA-transformed features
        Zs = pca_stiff.transform(X_stiff_new)
        Zh = pca_hard.transform(X_hard_new)

        X_feat = np.hstack([Zs, Zh])

        # PCA features of the valid indents (input of SHAP_analysis.ipynb)
        feat_names = (
            [f"Stiff_PC{k + 1}" for k in range(Zs.shape[1])]
            + [f"Hard_PC{k + 1}" for k in range(Zh.shape[1])]
        )
        pd.DataFrame(
            X_feat,
            columns=feat_names,
            index=pd.Index(names_ok, name="test_name"),
        ).to_csv(PREDICTIONS_DIR / "X_mapE_feat.csv")

        # Prediction variability from tree resampling
        mean_p, std_p, ent, p05, p95 = rf_tree_mc_proba(
            clf,
            X_feat,
            n_passes=MC_PASSES,
            frac_trees=FRAC_TREES,
            random_state=RANDOM_SEED,
        )

        pred_mc = clf.classes_[np.argmax(mean_p, axis=1)]

        # Collect predictions and uncertainty metrics
        for i, name in enumerate(names_ok):

            rows.append({
                "test_name": name,
                "predicted_label": int(y_pred[i]),
                "prob_class_0": float(prob_class_0[i]),
                "prob_class_1": float(prob_class_1[i]),
                "confidence": float(confidences[i]),
                "pred_label_mc": int(pred_mc[i]),
                "p_class0_mean": float(mean_p[i, 0]),
                "p_class1_mean": float(mean_p[i, 1]),
                "p_class1_std": float(std_p[i, 1]),
                "entropy": float(ent[i]),
                "p_class1_p05": float(p05[i, 1]),
                "p_class1_p95": float(p95[i, 1]),
                "interval_width_class1": float(
                    p95[i, 1] - p05[i, 1]
                ),
                "reason": "classified",
            })

    else:
        print("No valid samples for RF classification.")

    # --------------------------------------------------------
    # Save predictions and uncertainty
    # --------------------------------------------------------

    df_all = pd.DataFrame(rows)

    if not df_all.empty:
        df_all["Test"] = df_all["test_name"].map(
            lambda name: int(get_test_id(name))
        )
        df_all = df_all.sort_values(
            by="Test"
        ).reset_index(drop=True)

    df_all.to_excel(pred_xlsx_path, index=False)

    print(f"Saved predictions to: {pred_xlsx_path}")

    if not df_all.empty:
        print(df_all.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
