
"""
Plot depth-dependent PCA loadings for hardness and stiffness.

Reads the PCA loadings generated during model training and
visualizes how individual components vary with indentation depth.
"""

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

# ------------------------------------------------------------
# Project paths
# ------------------------------------------------------------

SCRIPT_DIR = Path(__file__).resolve().parent
RF_DIR = SCRIPT_DIR.parent
PIPELINES_DIR = RF_DIR.parent
PROJECT_ROOT = PIPELINES_DIR.parent

INTERPRETABILITY_DIR = (
    PROJECT_ROOT / "Outputs" / "RF" / "interpretability_outputs"
)

# ------------------------------------------------------------
# User config
# ------------------------------------------------------------

PC_INDICES = (1, 2)

# ------------------------------------------------------------
# Load PCA loadings
# ------------------------------------------------------------

def load_pca_loadings_txt(txt_path):
    """Read depth-dependent PCA loading profiles from TXT."""

    if not txt_path.is_file():
        raise FileNotFoundError(f"File not found: {txt_path}")

    data = np.loadtxt(txt_path, skiprows=1, ndmin=2)

    depth_nm = data[:, 0]
    pcs = data[:, 1:]

    return depth_nm, pcs


# ------------------------------------------------------------
# Plot PCA loadings
# ------------------------------------------------------------

def plot_loadings(depth_nm, pcs, pc_indices=(1, 2),
                  ylabel="PC loading"):

    colors = ["blue", "deeppink"]

    for i, idx in enumerate(pc_indices):
        pc_loading = pcs[:, idx - 1]

        plt.plot(
            depth_nm,
            pc_loading,
            color=colors[i],
            linewidth=2,
            label=f"PC{idx}"
        )

    plt.xlabel("Depth (nm)", fontsize=18)
    plt.ylabel(ylabel, fontsize=18)

    plt.ylim(-0.15, 0.20)
    plt.axhline(0, color="gray", linewidth=1)

    plt.legend(fontsize=14)
    plt.xticks(fontsize=16)
    plt.yticks(fontsize=16)
    plt.grid(False)
    plt.tight_layout()


# ------------------------------------------------------------
# Main
# ------------------------------------------------------------

def main():

    stiff_txt = INTERPRETABILITY_DIR / "stiffness_loadings.txt"
    hard_txt = INTERPRETABILITY_DIR / "hardness_loadings.txt"

    # Hardness PCA loadings
    depth_hard, pcs_hard = load_pca_loadings_txt(hard_txt)

    plt.figure(figsize=(6, 5))
    plot_loadings(
        depth_hard,
        pcs_hard,
        pc_indices=PC_INDICES,
        ylabel="PC loading – hardness"
    )

    plt.show()

    # Stiffness PCA loadings
    depth_stiff, pcs_stiff = load_pca_loadings_txt(stiff_txt)

    plt.figure(figsize=(6, 5))
    plot_loadings(
        depth_stiff,
        pcs_stiff,
        pc_indices=PC_INDICES,
        ylabel="PC loading – stiffness"
    )

    plt.show()


if __name__ == "__main__":
    main()
