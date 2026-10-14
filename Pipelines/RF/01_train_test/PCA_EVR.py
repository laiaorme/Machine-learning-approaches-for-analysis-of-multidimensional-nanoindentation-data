
"""
Inspect the PCA explained variance of hardness and stiffness curves.

Uses the same curve preprocessing functions as main_PCA_RF.py,
fits PCA with all available components, and saves EVR tables and plots.
The depth window can be configured independently of the main training script.
"""

import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

# ------------------------------------------------------------
# Project paths
# ------------------------------------------------------------

SCRIPT_DIR = Path(__file__).resolve().parent
RF_DIR = SCRIPT_DIR.parent
PIPELINES_DIR = RF_DIR.parent
PROJECT_ROOT = PIPELINES_DIR.parent

if str(RF_DIR) not in sys.path:
    sys.path.insert(0, str(RF_DIR))

from functions import (
    load_labels,
    get_test_filepath,
    process_test_file,
    downsample_equispaced,
    save_pca_explained_variance,
)

# ------------------------------------------------------------
# User config
# ------------------------------------------------------------

excel_path = PROJECT_ROOT / "Data" / "training_labels.xlsx"
data_base = PROJECT_ROOT / "Data"
output_dir = (
    PROJECT_ROOT / "Outputs" / "RF"
    / "interpretability_outputs" / "pca_evr"
)

output_dir.mkdir(parents=True, exist_ok=True)

# Independent depth window for PCA EVR analysis
DEPTH_MIN_NM = 50.0
DEPTH_MAX_NM = 100.0

# ------------------------------------------------------------
# Plot individual and cumulative explained variance
# ------------------------------------------------------------

def plot_evr_curve(pca_obj, out_path, title, max_components=20):
    """Save a plot of individual and cumulative EVR for one PCA."""

    evr = np.asarray(pca_obj.explained_variance_ratio_, dtype=float)
    cum = np.cumsum(evr)

    k = min(max_components, len(evr))
    comps = np.arange(1, k + 1, dtype=int)

    plt.figure(figsize=(6, 4))
    plt.plot(
        comps, evr[:k],
        marker="o", linestyle="None",
        label="Individual EVR"
    )
    plt.plot(
        comps, cum[:k],
        marker="s", linestyle="None",
        label="Cumulative EVR"
    )

    plt.xlabel("Principal component")
    plt.ylabel("Explained variance ratio")
    plt.grid(True, alpha=0.2)
    plt.title(title)
    plt.xticks(comps)

    plt.legend(
        loc="center right",
        bbox_to_anchor=(1, 0.5),
        frameon=True,
        edgecolor="black"
    )

    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


# ------------------------------------------------------------
# Plot combined hardness and stiffness explained variance
# ------------------------------------------------------------

def plot_evr_both(pca_hard, pca_stiff, out_path, max_components=20):
    """Save a comparison of cumulative hardness and stiffness EVR."""

    evr_h = np.asarray(pca_hard.explained_variance_ratio_, dtype=float)
    evr_s = np.asarray(pca_stiff.explained_variance_ratio_, dtype=float)

    cum_h = np.cumsum(evr_h)
    cum_s = np.cumsum(evr_s)

    k = min(max_components, len(evr_h), len(evr_s))
    comps = np.arange(1, k + 1, dtype=int)

    plt.figure(figsize=(7, 4.5))

    plt.plot(
        comps, cum_h[:k],
        marker="s", linestyle="None",
        label="Hardness Cumulative EVR"
    )

    plt.plot(
        comps, cum_s[:k],
        marker="D", linestyle="None",
        label="Stiffness Cumulative EVR"
    )

    plt.xlabel("Principal component")
    plt.ylabel("Explained variance ratio")
    plt.grid(True, alpha=0.2)
    plt.xticks(comps)

    plt.legend(
        loc="center right",
        bbox_to_anchor=(1, 0.5),
        frameon=True,
        edgecolor="black"
    )

    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


# ------------------------------------------------------------
# Load labels and experimental curves
# ------------------------------------------------------------

test_names, labels = load_labels(excel_path)
test_names = [str(n).strip() for n in test_names]

print(f"Total samples (from Excel): {len(labels)}")
print(f"Class 0: {labels.count(0)}, Class 1: {labels.count(1)}")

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
# Choose a common curve length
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
# Downsample curves
# ------------------------------------------------------------

X_stiff = np.vstack([
    downsample_equispaced(s, target_len)
    for s in curves_stiff_raw
])

X_hard = np.vstack([
    downsample_equispaced(h, target_len)
    for h in curves_hard_raw
])

print(
    f"Final matrices -> X_stiff: {X_stiff.shape}, "
    f"X_hard: {X_hard.shape}"
)

# ------------------------------------------------------------
# Fit PCA with all available components
# ------------------------------------------------------------

pca_stiff_full = PCA(n_components=None, random_state=42)
pca_stiff_full.fit(X_stiff)

pca_hard_full = PCA(n_components=None, random_state=42)
pca_hard_full.fit(X_hard)

# ------------------------------------------------------------
# Save explained variance tables
# ------------------------------------------------------------

evr_excel_path = output_dir / "pca_variance_full.xlsx"

save_pca_explained_variance(
    pca_stiff_full,
    pca_hard_full,
    evr_excel_path
)

print(f"Saved full EVR tables to: {evr_excel_path}")

# ------------------------------------------------------------
# Save individual EVR plots
# ------------------------------------------------------------

stiff_plot_path = output_dir / "stiffness_EVR_curve.png"
hard_plot_path = output_dir / "hardness_EVR_curve.png"

plot_evr_curve(
    pca_stiff_full,
    stiff_plot_path,
    "Stiffness PCA EVR"
)

plot_evr_curve(
    pca_hard_full,
    hard_plot_path,
    "Hardness PCA EVR"
)

print("Saved EVR plots to:")
print(f"  {stiff_plot_path}")
print(f"  {hard_plot_path}")

# ------------------------------------------------------------
# Save combined EVR plot
# ------------------------------------------------------------

both_plot_path = output_dir / "EVR_Hardness_vs_Stiffness.png"

plot_evr_both(
    pca_hard_full,
    pca_stiff_full,
    both_plot_path,
    max_components=10
)

print(f"Saved combined EVR plot to: {both_plot_path}")
print("Done.")
