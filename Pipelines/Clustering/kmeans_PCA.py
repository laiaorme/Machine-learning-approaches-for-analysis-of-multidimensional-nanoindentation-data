"""
Cluster Map-E curves and experimental H/E using K-means.
"""

from sklearn.cluster import KMeans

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
N_INIT = 20

SHOW_PLOTS = True


# ------------------------------------------------------------
# Output paths
# ------------------------------------------------------------

OUTPUT_DIR = (
    PROJECT_ROOT
    / "Outputs"
    / "Clustering"
    / "Map-E"
    / "KMeans"
    / experiment_name(FEATURE_MODE, USE_PCA)
)


# ------------------------------------------------------------
# Main
# ------------------------------------------------------------

def main():
    # 1. Load and align experimental data
    meta, stiffness, hardness = load_map_e_samples(
        target_array=TARGET_ARRAY,
        target_len=TARGET_LEN,
        depth_min_nm=DEPTH_MIN_NM,
        depth_max_nm=DEPTH_MAX_NM,
    )

    # 2. Construct features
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

    # 3. K-means clustering
    model = KMeans(
        n_clusters=N_CLUSTERS,
        random_state=RANDOM_STATE,
        n_init=N_INIT,
    )

    raw_labels = model.fit_predict(features)

    # 4. Record configuration
    config = {
        "method": "KMeans",
        "feature_mode": FEATURE_MODE,
        "use_pca": USE_PCA,
        "pca_components": (
            PCA_COMPONENTS if USE_PCA else None
        ),
        "n_clusters_requested": N_CLUSTERS,
        "n_init": N_INIT,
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
        "inertia": float(model.inertia_),
    }

    # 5. Save clustering assignments, statistics and plots
    save_clustering_results(
        meta,
        raw_labels,
        OUTPUT_DIR,
        "KMeans",
        config,
        explained,
        SHOW_PLOTS,
    )


if __name__ == "__main__":
    main()
