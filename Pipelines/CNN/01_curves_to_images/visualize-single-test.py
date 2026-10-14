
"""
Visualize nanoindentation curves and their GAF representations.

Loads a selected indentation test from FemtoTools TXT files or an
iMicro Excel file, applies smoothing and depth filtering,
and displays the curves alongside their GAF images.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter
from pyts.image import GramianAngularField

# ------------------------------------------------------------
# Project paths
# ------------------------------------------------------------

SCRIPT_DIR = Path(__file__).resolve().parent
CNN_DIR = SCRIPT_DIR.parent
PIPELINES_DIR = CNN_DIR.parent
PROJECT_ROOT = PIPELINES_DIR.parent

DATA_DIR = PROJECT_ROOT / "Data"

# ------------------------------------------------------------
# User config
# ------------------------------------------------------------

INPUT_TYPE = "femto"  # "femto" or "imicro"
TEST_NUMBER = 0

DEPTH_MIN_NM = 20.0
DEPTH_MAX_NM = 120.0

# FemtoTools data
FEMTO_DIR = DATA_DIR / "Map-C"

# Optional iMicro data (adjust filename if needed)
IMICRO_EXCEL = DATA_DIR / "1-Co-150-ess.xlsx"

POLYORDER = 3
MAX_WINDOW = 51

# Fixed hardness range for GAF normalization (GPa)
HARD_MIN = 0.0
HARD_MAX = 35.0

# ------------------------------------------------------------
# GAF transformations
# ------------------------------------------------------------

def transform_gaf(series, method="summation"):
    """Normalize a curve to [-1, 1] and compute its GAF."""

    arr = np.asarray(series, dtype=float)

    arr = (
        2 * (arr - arr.min())
        / (arr.max() - arr.min())
        - 1
    )

    gaf = GramianAngularField(method=method)
    return gaf.fit_transform(arr.reshape(1, -1))[0]


def transform_gaf_fixed(
    series,
    method="summation",
    vmin=HARD_MIN,
    vmax=HARD_MAX,
):
    """Compute a GAF using a fixed hardness range."""

    arr = np.clip(series, vmin, vmax)
    scaled = 2 * (arr - vmin) / (vmax - vmin) - 1

    gaf = GramianAngularField(method=method)
    return gaf.fit_transform(scaled.reshape(1, -1))[0]


# ------------------------------------------------------------
# Load iMicro data
# ------------------------------------------------------------

def load_imicro(test):
    """Read depth, hardness, stiffness, and modulus from Excel."""

    df = pd.read_excel(
        IMICRO_EXCEL,
        sheet_name=f"Test {test}",
        header=0,
    )

    df = df.iloc[1:].dropna(
        subset=["DEPTH", "HARDNESS"]
    )

    depth = pd.to_numeric(
        df["DEPTH"], errors="coerce"
    ).values

    hardness = pd.to_numeric(
        df["HARDNESS"], errors="coerce"
    ).values

    if "STIFFNESS" in df.columns:
        stiffness = pd.to_numeric(
            df["STIFFNESS"], errors="coerce"
        ).values

    else:
        load = pd.to_numeric(
            df["LOAD"], errors="coerce"
        ).values

        stiffness = np.gradient(load, depth)

    if "Reduced Mod." in df.columns:
        reduced_modulus = pd.to_numeric(
            df["Reduced Mod."], errors="coerce"
        ).values

    else:
        reduced_modulus = stiffness

    return depth, hardness, stiffness, reduced_modulus


# ------------------------------------------------------------
# Load FemtoTools data
# ------------------------------------------------------------

def load_femto(test):
    """Read and smooth curves from FemtoTools TXT files."""

    files = sorted(FEMTO_DIR.glob(f"*_{test}.txt"))

    if not files:
        raise FileNotFoundError(
            f"No TXT files for test {test} in {FEMTO_DIR}"
        )

    dfs = []

    for file_path in files:

        df = pd.read_csv(
            file_path,
            sep="\t",
            skiprows=[0, 1, 3],
            engine="python",
            encoding="latin1",
        )

        required = [
            "Contact Depth",
            "Hardness",
            "Stiffness",
            "Reduced Mod.",
        ]

        for col in required:
            df[col] = pd.to_numeric(
                df.get(col), errors="coerce"
            )

        df = df.dropna(subset=required)

        df = df[
            (df["Contact Depth"] > 0.01)
            & (df["Hardness"] >= 1)
            & (df["Stiffness"] >= 1)
        ]

        if not df.empty:
            dfs.append(df)

    if not dfs:
        raise ValueError(
            f"No valid data for test {test}."
        )

    df = pd.concat(
        dfs, ignore_index=True
    ).sort_values("Contact Depth")

    # Convert contact depth from micrometers to nanometers
    depth = df["Contact Depth"].to_numpy() * 1000

    # Savitzky-Golay smoothing window
    n = len(df)

    window = min(
        MAX_WINDOW,
        n if n % 2 else n - 1
    )

    window = max(window, POLYORDER + 2)

    if window % 2 == 0:
        window -= 1

    # Convert hardness and reduced modulus from MPa to GPa.
    # Convert stiffness from N/m to kN/m.
    hardness = (
        savgol_filter(df["Hardness"], window, POLYORDER)
        / 1000
    )

    stiffness = (
        savgol_filter(df["Stiffness"], window, POLYORDER)
        / 1000
    )

    reduced_modulus = (
        savgol_filter(df["Reduced Mod."], window, POLYORDER)
        / 1000
    )

    return depth, hardness, stiffness, reduced_modulus


# ------------------------------------------------------------
# Main
# ------------------------------------------------------------

def main():

    # Load selected indentation
    if INPUT_TYPE == "imicro":
        depth, hardness, stiffness, red_mod = load_imicro(
            TEST_NUMBER
        )

    elif INPUT_TYPE == "femto":
        depth, hardness, stiffness, red_mod = load_femto(
            TEST_NUMBER
        )

    else:
        raise ValueError(
            "INPUT_TYPE must be 'femto' or 'imicro'."
        )

    # Select indentation depth range
    mask = (
        (depth >= DEPTH_MIN_NM)
        & (depth <= DEPTH_MAX_NM)
    )

    tr_depth = depth[mask]
    tr_hard = hardness[mask]
    tr_stiff = stiffness[mask]
    tr_redmod = red_mod[mask]

    if tr_depth.size == 0:
        raise ValueError(
            "No data in the selected depth range."
        )

    # Generate GAF representations
    hard_gaf = transform_gaf_fixed(tr_hard)
    stiff_gaf = transform_gaf(tr_stiff)
    redmod_gaf = transform_gaf(tr_redmod)

    # --------------------------------------------------------
    # Plot curves and GAF images
    # --------------------------------------------------------

    fig, ax = plt.subplots(3, 2, figsize=(8, 12))

    # Hardness
    ax[0, 0].plot(tr_depth, tr_hard, linewidth=2)
    ax[0, 0].set_title(
        f"Hardness Curve\n"
        f"[{DEPTH_MIN_NM}, {DEPTH_MAX_NM}] nm"
    )
    ax[0, 0].set_xlabel("Depth (nm)")
    ax[0, 0].set_ylabel("Hardness (GPa)")
    ax[0, 0].grid(True)

    ax[0, 1].imshow(
        hard_gaf, cmap="rainbow", origin="upper"
    )
    ax[0, 1].axis("off")
    ax[0, 1].set_title("Fixed-Range GAF Hardness")

    # Stiffness
    ax[1, 0].plot(tr_depth, tr_stiff, linewidth=2)
    ax[1, 0].set_title("Stiffness Curve")
    ax[1, 0].set_xlabel("Depth (nm)")
    ax[1, 0].set_ylabel("Stiffness (kN/m)")
    ax[1, 0].grid(True)

    ax[1, 1].imshow(
        stiff_gaf, cmap="rainbow", origin="upper"
    )
    ax[1, 1].axis("off")
    ax[1, 1].set_title("Standard GAF Stiffness")

    # Reduced modulus
    ax[2, 0].plot(tr_depth, tr_redmod, linewidth=2)
    ax[2, 0].set_title("Reduced Modulus Curve")
    ax[2, 0].set_xlabel("Depth (nm)")
    ax[2, 0].set_ylabel("Reduced Modulus (GPa)")
    ax[2, 0].grid(True)

    ax[2, 1].imshow(
        redmod_gaf, cmap="rainbow", origin="upper"
    )
    ax[2, 1].axis("off")
    ax[2, 1].set_title("Standard GAF Reduced Modulus")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
