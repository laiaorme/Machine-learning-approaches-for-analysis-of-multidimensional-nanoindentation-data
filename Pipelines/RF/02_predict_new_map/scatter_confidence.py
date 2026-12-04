
"""
Plot a spatial map of predicted WC probability.

Combines indentation coordinates with Random Forest predictions
to visualize phase similarity across the independent map.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize


# ------------------------------------------------------------
# Project paths
# ------------------------------------------------------------

SCRIPT_DIR = Path(__file__).resolve().parent
RF_DIR = SCRIPT_DIR.parent
PIPELINES_DIR = RF_DIR.parent
PROJECT_ROOT = PIPELINES_DIR.parent

DATA_DIR = PROJECT_ROOT / "Data"
PREDICTIONS_DIR = PROJECT_ROOT / "Outputs" / "RF" / "map_E_predictions"

# ------------------------------------------------------------
# User config
# ------------------------------------------------------------

SAMPLE_NAME = "mapE"
DEPTH_LABEL = "80"

matrix_txt = DATA_DIR / "slice_mapE.txt"
results_xlsx = PREDICTIONS_DIR / "new_predictions_Map-E_RF.xlsx"

sheet_name = "Sheet1"

# True: tree-resampling mean | False: standard RF probability
USE_MC_MEAN = False

# Plot appearance
PIXEL_SIZE = 300
FIGSIZE = (10, 10)
DPI = 600

ANNOTATE_IDS = False
INVERT_AXES = False

VMIN_PROB = 0.0
VMAX_PROB = 1.0
C_NAN = "white"

# ------------------------------------------------------------
# Colormap
# ------------------------------------------------------------

phase_cmap = LinearSegmentedColormap.from_list(
    "wc_probability",
    [
        (0.0, "royalblue"),
        (0.5, "#3f3f3f"),
        (1.0, "tomato"),
    ],
    N=256,
)

phase_cmap.set_bad(C_NAN)

norm_prob = Normalize(vmin=VMIN_PROB, vmax=VMAX_PROB)

# ------------------------------------------------------------
# Normalize indentation IDs
# ------------------------------------------------------------

def normalize_test_id(value):
    """Extract a numeric test ID from a filename or table value."""

    text = str(value).strip()
    last_part = Path(text).stem.split("_")[-1]

    try:
        return str(int(float(last_part)))
    except (ValueError, TypeError, OverflowError):
        return None


# ------------------------------------------------------------
# Load indentation coordinates
# ------------------------------------------------------------

grid = pd.read_csv(matrix_txt, sep="\t")
grid.columns = grid.columns.astype(str).str.strip()

id_col = next(
    (c for c in ["Test", "TestID", "TestName"]
     if c in grid.columns),
    None,
)

if id_col is None:
    raise ValueError(
        "Grid must contain Test, TestID, or TestName."
    )

for col in ["X", "Y"]:
    if col not in grid.columns:
        raise ValueError(f"Missing coordinate column: {col}")

    grid[col] = pd.to_numeric(
        grid[col], errors="coerce"
    )

grid = grid.dropna(subset=["X", "Y"]).copy()
grid["Test_key"] = grid[id_col].map(normalize_test_id)

# ------------------------------------------------------------
# Load Random Forest predictions
# ------------------------------------------------------------

res = pd.read_excel(
    results_xlsx,
    sheet_name=sheet_name,
    engine="openpyxl",
)

if "test_name" not in res.columns:
    raise ValueError("Missing test_name column.")

# Select the probability source
prob_col = (
    "p_class1_mean" if USE_MC_MEAN else "prob_class_1"
)

if prob_col not in res.columns:
    raise ValueError(
        f"Missing probability column: {prob_col}"
    )

# Exclude failed predictions
if "reason" in res.columns:
    res = res[
        res["reason"].astype(str).str.strip() == "classified"
    ].copy()

res["Test_key"] = res["test_name"].map(normalize_test_id)
res = res.dropna(subset=["Test_key"]).copy()

if res["Test_key"].duplicated().any():
    raise ValueError("Duplicate test IDs in prediction Excel.")

# ------------------------------------------------------------
# Match coordinates and predictions
# ------------------------------------------------------------

df = grid.merge(
    res[["Test_key", prob_col]],
    on="Test_key",
    how="left",
    validate="many_to_one",
)

z = pd.to_numeric(
    df[prob_col], errors="coerce"
).to_numpy(dtype=float)

X = df["X"].to_numpy(dtype=float)
Y = df["Y"].to_numpy(dtype=float)

is_ok = np.isfinite(z)
is_nan = ~is_ok

print(f"Total grid points: {len(df)}")
print(f"Matched predictions: {is_ok.sum()}")
print(f"Missing predictions: {is_nan.sum()}")

# ------------------------------------------------------------
# Plot spatial probability map
# ------------------------------------------------------------

fig, ax = plt.subplots(figsize=FIGSIZE)

# Missing or invalid predictions
if is_nan.any():
    ax.scatter(
        X[is_nan],
        Y[is_nan],
        c=C_NAN,
        s=PIXEL_SIZE,
        marker="s",
        linewidths=0,
    )

# Valid predictions
sc = None

if is_ok.any():
    sc = ax.scatter(
        X[is_ok],
        Y[is_ok],
        c=z[is_ok],
        cmap=phase_cmap,
        norm=norm_prob,
        s=PIXEL_SIZE,
        marker="s",
        linewidths=0,
    )

ax.set_aspect("equal")
ax.set_xlabel("X Position [µm]", fontsize=20)
ax.set_ylabel("Y Position [µm]", fontsize=20)
ax.tick_params(labelsize=18)

if INVERT_AXES:
    ax.invert_xaxis()
    ax.invert_yaxis()

# ------------------------------------------------------------
# Colorbar
# ------------------------------------------------------------

if sc is not None:

    cbar = fig.colorbar(
        sc,
        ax=ax,
        orientation="horizontal",
        pad=0.08,
        fraction=0.046,
        location="top",
    )

    cbar.ax.xaxis.set_ticks_position("top")
    cbar.ax.xaxis.set_label_position("top")
    cbar.ax.set_title("WC probability", fontsize=18, pad=10)
    cbar.ax.tick_params(labelsize=16)

else:
    ax.set_title("WC probability", fontsize=18)

# ------------------------------------------------------------
# Optional test ID annotations
# ------------------------------------------------------------

if ANNOTATE_IDS:
    for x, y, test_id in zip(X, Y, df["Test_key"]):
        ax.text(
            x, y, str(test_id),
            ha="center",
            va="center",
            fontsize=1,
            color="red",
            fontweight="bold",
        )

# ------------------------------------------------------------
# Save figure
# ------------------------------------------------------------

PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)

out_png = PREDICTIONS_DIR / (
    f"Class1Mean_{SAMPLE_NAME}_d{DEPTH_LABEL}.png"
)

fig.savefig(
    out_png,
    dpi=DPI,
    bbox_inches="tight",
)

print(f"Saved: {out_png}")

plt.show()
