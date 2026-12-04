"""
Cluster Map-E curves and experimental H/E using a Gaussian mixture model.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture

from clustering_utils import (
    PROJECT_ROOT,
    build_features,
    experiment_name,
    load_map_e_samples,
    save_clustering_results,
)


# ------------------------------------------------------------
# User configuration
# ------------------------------------------------------------

# Article setting (Fig. 3d, Supp. Fig. 8): depth-averaged hardness only,
# two clusters (Fig. 3e uses N_CLUSTERS = 3 with K-means).
FEATURE_MODE = "H_only"  # "H_only", "HE_only" or "curves_HE"
USE_PCA = False

PCA_COMPONENTS = 4  # used only when USE_PCA = True
N_CLUSTERS = 2

TARGET_ARRAY = 17
TARGET_LEN = 169

DEPTH_MIN_NM = 20.0
DEPTH_MAX_NM = 100.0

RANDOM_STATE = 42
COVARIANCE_TYPE = "full"
REG_COVAR = 1e-6

# Optional model-selection diagnostic
SAVE_SELECTION_CRITERIA = False
MAX_CLUSTERS = 10

# This is a nonstandard modified BIC, preserved for comparison.
MODIFIED_BIC_PENALTY = 10.0

SHOW_PLOTS = True


# ------------------------------------------------------------
# Output paths
# ------------------------------------------------------------

OUTPUT_DIR = (
    PROJECT_ROOT
    / "Outputs"
    / "Clustering"
    / "Map-E"
    / "GMM"
    / experiment_name(FEATURE_MODE, USE_PCA)
)


# ------------------------------------------------------------
# Optional BIC / AIC analysis
# ------------------------------------------------------------

def save_selection_criteria(features):
    n_max = min(MAX_CLUSTERS, len(features))
    rows = []

    for k in range(1, n_max + 1):
        model = GaussianMixture(
            n_components=k,
            covariance_type=COVARIANCE_TYPE,
            reg_covar=REG_COVAR,
            random_state=RANDOM_STATE,
        ).fit(features)

        bic = model.bic(features)
        aic = model.aic(features)

        rows.append({
            "clusters": k,
            "BIC": bic,
            "AIC": aic,
            "modified_BIC": (
                bic
                + MODIFIED_BIC_PENALTY
                * k
                * np.log(len(features))
            ),
        })

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    criteria = pd.DataFrame(rows)

    criteria.to_csv(
        OUTPUT_DIR / "model_selection_criteria.csv",
        index=False,
    )

    fig, ax = plt.subplots(figsize=(8, 5))

    for name in ("BIC", "AIC", "modified_BIC"):
        ax.plot(
            criteria["clusters"],
            criteria[name],
            marker="o",
            label=name,
        )

    ax.set_xlabel("Number of clusters")
    ax.set_ylabel("Criterion value")
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "model_selection_criteria.png",
        dpi=300,
    )

    if SHOW_PLOTS:
        plt.show()
    else:
        plt.close(fig)


# ------------------------------------------------------------
# Main
# ------------------------------------------------------------

def main():
    if (
        FEATURE_MODE == "curves_HE"
        and not USE_PCA
        and COVARIANCE_TYPE == "full"
    ):
        raise ValueError(
            "Full-covariance GMM on 340 uncompressed features "
            "is a risky comparison. Use FEATURE_MODE='HE_only' "
            "with USE_PCA=False, or explicitly choose "
            "COVARIANCE_TYPE='diag' for a different model."
        )

    # 1. Load experimental curves and H/E
    meta, stiffness, hardness = load_map_e_samples(
        target_array=TARGET_ARRAY,
        target_len=TARGET_LEN,
        depth_min_nm=DEPTH_MIN_NM,
        depth_max_nm=DEPTH_MAX_NM,
    )

    # 2. Construct features, optionally applying PCA
    features, explained = build_features(
        meta,
        stiffness,
        hardness,
        feature_mode=FEATURE_MODE,
        use_pca=USE_PCA,
        n_components=PCA_COMPONENTS,
        random_state=RANDOM_STATE,
    )

    if not 1 <= N_CLUSTERS <= len(meta):
        raise ValueError(
            "N_CLUSTERS must be between 1 and the sample count"
        )

    # 3. Optional BIC / AIC curves
    if SAVE_SELECTION_CRITERIA:
        save_selection_criteria(features)

    # 4. Fit GMM
    model = GaussianMixture(
        n_components=N_CLUSTERS,
        covariance_type=COVARIANCE_TYPE,
        reg_covar=REG_COVAR,
        random_state=RANDOM_STATE,
    )

    raw_labels = model.fit_predict(features)

    # 5. Save experiment information
    config = {
        "method": "GMM",
        "feature_mode": FEATURE_MODE,
        "use_pca": USE_PCA,
        "pca_components": (
            PCA_COMPONENTS if USE_PCA else None
        ),
        "n_clusters_requested": N_CLUSTERS,
        "covariance_type": COVARIANCE_TYPE,
        "reg_covar": REG_COVAR,
        "random_state": RANDOM_STATE,
        "target_array": TARGET_ARRAY,
        "target_len": TARGET_LEN,
        "depth_min_nm": DEPTH_MIN_NM,
        "depth_max_nm": DEPTH_MAX_NM,
        "scalar_weight": (
            "sqrt(target_len) per H and E, "
            "curves_HE mode only"
        ),
        "modulus_source": (
            "Data/slice_mapE.txt: MODULUS "
            "(elastic modulus, NOT reduced modulus)"
        ),
        "n_samples": len(meta),
        "feature_dimensions": features.shape[1],
    }

    # 6. Export assignments and plots
    save_clustering_results(
        meta,
        raw_labels,
        OUTPUT_DIR,
        "GMM",
        config,
        explained,
        SHOW_PLOTS,
    )


if __name__ == "__main__":
    main()
