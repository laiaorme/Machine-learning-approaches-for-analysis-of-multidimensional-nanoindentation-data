
"""
Plot nanoindentation hardness and stiffness curves colored by
predicted phase probabilities or entropy.

Combines experimental FemtoTools curves with Random Forest
predictions to visualize phase classification and uncertainty.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize, LinearSegmentedColormap

# ------------------------------------------------------------
# Project paths
# ------------------------------------------------------------

SCRIPT_DIR = Path(__file__).resolve().parent
RF_DIR = SCRIPT_DIR.parent
PIPELINES_DIR = RF_DIR.parent
PROJECT_ROOT = PIPELINES_DIR.parent

DATA_DIR = PROJECT_ROOT / "Data" / "Map-E"
PREDICTIONS_DIR = PROJECT_ROOT / "Outputs" / "RF" / "map_E_predictions"

EXCEL_FILE = PREDICTIONS_DIR / "new_predictions_Map-E_RF.xlsx"

# ------------------------------------------------------------
# Plot configuration
# ------------------------------------------------------------

# True: all tests | False: selected tests only
PLOT_ALL_TESTS = True
SELECTED_TESTS = [1,2,3]

# Curve smoothing
POLYORDER = 2
MIN_WIN = 51

# Plot appearance
LINE_ALPHA = 1.0
LINE_WIDTH = 3

# Contact depth range (nm)
XMIN_NM, XMAX_NM = 20, 100

# Entropy color scale
ENTROPY_VMIN = 0.0
ENTROPY_VMAX = 0.6

# Optional entropy filtering
USE_ENTROPY_FILTER = True
ENTROPY_FILTER_MIN = 0.0
ENTROPY_FILTER_MAX = 0.4

# ------------------------------------------------------------
# Colormaps
# ------------------------------------------------------------

cmap0 = LinearSegmentedColormap.from_list(
    "gray_to_blue", ["silver", "tab:blue"]
)

cmapE = LinearSegmentedColormap.from_list(
    "gray_to_purple", ["silver", "purple"]
)

phase_cmap = LinearSegmentedColormap.from_list(
    "wc_probability",
    [(0.0, "royalblue"), (0.5, "silver"), (1.0, "tomato")],
    N=256,
)

# ------------------------------------------------------------
# Test ID helpers
# ------------------------------------------------------------

def normalize_test_id(value):
    """Extract a numeric test ID from a filename or Excel value."""

    text = str(value).strip()
    last_part = Path(text).stem.split("_")[-1]

    try:
        return str(int(float(last_part)))
    except (ValueError, TypeError, OverflowError):
        return None


def get_test_id_from_filename(file_path):
    """Extract the test number from a FemtoTools TXT filename."""
    return normalize_test_id(Path(file_path).stem)


# ------------------------------------------------------------
# Select indentations
# ------------------------------------------------------------

if PLOT_ALL_TESTS:
    SELECTED_TESTS_STR = None
else:
    SELECTED_TESTS_STR = {
        str(int(t)) for t in SELECTED_TESTS
    }

# ------------------------------------------------------------
# Load prediction results
# ------------------------------------------------------------

df = pd.read_excel(EXCEL_FILE)

if "test_name" not in df.columns:
    raise ValueError("Excel does not contain 'test_name'.")

# Keep only successfully classified indentations
if "reason" in df.columns:
    df = df[
        df["reason"].astype(str).str.strip() == "classified"
    ].copy()

df["test_name"] = df["test_name"].map(normalize_test_id)
df = df.dropna(subset=["test_name"]).copy()

if df["test_name"].duplicated().any():
    raise ValueError("Duplicate test IDs found in prediction Excel.")

if SELECTED_TESTS_STR is not None:
    df = df[
        df["test_name"].isin(SELECTED_TESTS_STR)
    ].copy()

# Prefer tree-resampling mean probabilities when available
if {"p_class0_mean", "p_class1_mean"}.issubset(df.columns):
    col_p0 = "p_class0_mean"
    col_p1 = "p_class1_mean"

elif {"prob_class_0", "prob_class_1"}.issubset(df.columns):
    col_p0 = "prob_class_0"
    col_p1 = "prob_class_1"

else:
    raise ValueError("No class probability columns found.")

has_entropy = "entropy" in df.columns

df[col_p0] = pd.to_numeric(df[col_p0], errors="coerce")
df[col_p1] = pd.to_numeric(df[col_p1], errors="coerce")

df = df.dropna(subset=[col_p0, col_p1]).copy()

if has_entropy:
    df["entropy"] = pd.to_numeric(
        df["entropy"], errors="coerce"
    )

prob0 = dict(zip(df["test_name"], df[col_p0]))
prob1 = dict(zip(df["test_name"], df[col_p1]))

ent = (
    dict(zip(df["test_name"], df["entropy"]))
    if has_entropy else {}
)

print(f"Usable predictions: {len(df)}")

# ------------------------------------------------------------
# Load experimental TXT files
# ------------------------------------------------------------

txt_files = sorted(DATA_DIR.glob("*.txt"))

if not txt_files:
    raise FileNotFoundError(
        f"No experimental TXT files found in {DATA_DIR}"
    )

if SELECTED_TESTS_STR is not None:
    txt_files = [
        fp for fp in txt_files
        if get_test_id_from_filename(fp) in SELECTED_TESTS_STR
    ]

common = {
    get_test_id_from_filename(fp) for fp in txt_files
}.intersection(prob0.keys())

print(f"Matching test IDs: {len(common)}")

if not common:
    raise RuntimeError(
        "No matching test IDs between experimental data and predictions."
    )

# ------------------------------------------------------------
# Read experimental curves
# ------------------------------------------------------------

def read_femto_txt(file_path):
    """Read contact depth, hardness, and stiffness from a FemtoTools TXT."""

    with open(file_path, "r", encoding="latin1") as f:
        lines = f.readlines()

    hdr_idx = next(
        (i for i, line in enumerate(lines)
         if line.strip().startswith("Index")),
        None,
    )

    if hdr_idx is None:
        return pd.DataFrame()

    df_txt = pd.read_csv(
        file_path,
        sep="\t",
        header=hdr_idx,
        skiprows=[hdr_idx + 1],
        encoding="latin1",
        engine="python",
    )

    df_txt.columns = df_txt.columns.astype(str).str.strip()

    required = ["Contact Depth", "Hardness", "Stiffness"]

    if not all(col in df_txt.columns for col in required):
        return pd.DataFrame()

    for col in required:
        df_txt[col] = pd.to_numeric(
            df_txt[col], errors="coerce"
        )

    df_txt = df_txt[
        (df_txt["Contact Depth"] > 0.020)
        & (df_txt["Hardness"] > 1)
    ].copy()

    df_txt = df_txt.dropna(subset=required)
    df_txt = df_txt.sort_values("Contact Depth")

    return df_txt.reset_index(drop=True)


def smooth_series(y):
    """Smooth a curve using a rolling median and Savitzky-Golay."""

    n = len(y)

    if n < 6:
        return np.asarray(y)

    win = max(MIN_WIN, int(n * 0.1))

    if win % 2 == 0:
        win += 1

    win = min(win, n - 1 if n % 2 == 0 else n)

    if win < 5:
        return np.asarray(y)

    if win <= POLYORDER:
        return np.asarray(y)

    y_med = pd.Series(y).rolling(
        win, center=True, min_periods=win // 2
    ).median()

    y_med = y_med.bfill().ffill()

    return savgol_filter(
        y_med.to_numpy(dtype=float),
        win,
        POLYORDER,
        mode="interp",
    )


# ------------------------------------------------------------
# Extract hardness and stiffness curves
# ------------------------------------------------------------

def hardness_getter(df_txt):

    depth_nm = df_txt["Contact Depth"].to_numpy() * 1000
    hardness_gpa = df_txt["Hardness"].to_numpy() / 1000

    return depth_nm, hardness_gpa


def stiffness_getter(df_txt):

    depth_nm = df_txt["Contact Depth"].to_numpy() * 1000
    stiffness_scaled = df_txt["Stiffness"].to_numpy() / 1e4

    return depth_nm, stiffness_scaled


# ------------------------------------------------------------
# Plot curves colored by probability or entropy
# ------------------------------------------------------------

def plot_family(ylabel, y_getter, values, cmap, norm,
                colorbar_label, entropy_filter=False):

    fig, ax = plt.subplots(figsize=(9, 6), dpi=300)
    sm = ScalarMappable(cmap=cmap, norm=norm)

    plotted = 0

    for fp in txt_files:

        test_id = get_test_id_from_filename(fp)

        if test_id not in values:
            continue

        value = float(values[test_id])

        if not np.isfinite(value):
            continue

        if entropy_filter and not (
            ENTROPY_FILTER_MIN <= value <= ENTROPY_FILTER_MAX
        ):
            continue

        df_txt = read_femto_txt(fp)

        if df_txt.empty:
            continue

        depth_nm, y = y_getter(df_txt)
        y_smooth = smooth_series(y)

        ax.plot(
            depth_nm,
            y_smooth,
            color=sm.to_rgba(value),
            alpha=LINE_ALPHA,
            linewidth=LINE_WIDTH,
        )

        plotted += 1

    ax.set_xlabel("Contact depth (nm)", fontsize=20)
    ax.set_ylabel(ylabel, fontsize=20)
    ax.set_xlim(XMIN_NM, XMAX_NM)
    ax.tick_params(labelsize=18)

    cb = fig.colorbar(sm, ax=ax)
    cb.set_label(colorbar_label, fontsize=20)
    cb.ax.tick_params(labelsize=18)

    fig.tight_layout()

    print(f"{colorbar_label}: {plotted} curves plotted")

    return fig


# ------------------------------------------------------------
# Generate figures
# ------------------------------------------------------------

prob_norm = Normalize(vmin=0, vmax=1)
entropy_norm = Normalize(
    vmin=ENTROPY_VMIN,
    vmax=ENTROPY_VMAX,
)

# Hardness colored by class 0 probability
plot_family(
    "Hardness (GPa)",
    hardness_getter,
    prob0,
    cmap0,
    prob_norm,
    "Class 0 probability",
)

# Hardness colored by WC probability
plot_family(
    "Hardness (GPa)",
    hardness_getter,
    prob1,
    phase_cmap,
    prob_norm,
    "WC probability",
)

# Stiffness colored by class 0 probability
plot_family(
    r"Stiffness ($\times 10^{-4}$ N/m)",
    stiffness_getter,
    prob0,
    cmap0,
    prob_norm,
    "Class 0 probability",
)

# Stiffness colored by WC probability
plot_family(
    r"Stiffness ($\times 10^{-4}$ N/m)",
    stiffness_getter,
    prob1,
    phase_cmap,
    prob_norm,
    "WC probability",
)

# Entropy plots
if has_entropy:

    plot_family(
        "Hardness (GPa)",
        hardness_getter,
        ent,
        cmapE,
        entropy_norm,
        "Entropy",
        entropy_filter=USE_ENTROPY_FILTER,
    )

    plot_family(
        r"Stiffness ($\times 10^{-4}$ N/m)",
        stiffness_getter,
        ent,
        cmapE,
        entropy_norm,
        "Entropy",
        entropy_filter=USE_ENTROPY_FILTER,
    )

print("Done. Showing figures...")
plt.show()
