
"""Plot Map-E indentation curves colored by CNN probabilities and uncertainty."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize
from scipy.signal import savgol_filter


# ------------------------------------------------------------
# Paths
# ------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[4]

DATA_DIR = PROJECT_ROOT / "Data" / "Map-E"

RESULTS_FILE = (
    PROJECT_ROOT / "Outputs" / "CNN" / "map_E_predictions"
    / "Results_mapE_MC_logits.xlsx"
)

OUTPUT_DIR = (
    PROJECT_ROOT / "Outputs" / "CNN" / "map_E_predictions"
    / "figures" / "curves"
)


# ------------------------------------------------------------
# User configuration
# ------------------------------------------------------------

SELECTED_TESTS = None

# Set to None to plot every available test.
# if you want specific tests: SELECTED_TESTS = [1,2,3]

POLYORDER = 2
MIN_WIN = 51

LINE_ALPHA = 1.0
LINE_WIDTH = 4

FIGSIZE = (9, 6)
DPI = 300
SAVE_FIGURES = False

X_LIMITS_NM = (20, 100)
HARDNESS_LIMITS_GPA = None
STIFFNESS_LIMITS = None
S2_OVER_P_LIMITS = (0, 20)


# ------------------------------------------------------------
# Colormaps
# ------------------------------------------------------------

CMAP_WC = LinearSegmentedColormap.from_list(
    "wc_probability",
    [
        (0.0, "royalblue"),
        (0.5, "silver"),
        (1.0, "tomato"),
    ],
)

CMAP_CLASS0 = LinearSegmentedColormap.from_list(
    "class0", ["silver", "tab:blue"]
)

CMAP_INFO = LinearSegmentedColormap.from_list(
    "information", ["purple", "silver"]
)


COLOR_CONFIG = {
    "Class_0_mean": (
        CMAP_CLASS0, "Binder probability", "class0_probability"
    ),
    "Class_1_mean": (
        CMAP_WC, "WC probability", "wc_probability"
    ),
    "H_mean": (
        CMAP_INFO, "Predictive entropy", "predictive_entropy"
    ),
    "mutual_info": (
        CMAP_INFO, "Mutual information", "mutual_information"
    ),
}

CURVE_CONFIG = {
    "hardness": (
        "Hardness [GPa]",
        HARDNESS_LIMITS_GPA,
    ),
    "stiffness": (
        r"Stiffness [$10^4$ N/m]",
        STIFFNESS_LIMITS,
    ),
    "s2_over_p": (
        r"$S^2/P$ [N/$\mu$m$^2$]",
        S2_OVER_P_LIMITS,
    ),
}


# ------------------------------------------------------------
# Read FemtoTools TXT
# ------------------------------------------------------------

def get_test_id(file_path):
    """Extract the numeric test ID after the last underscore."""
    token = Path(file_path).stem.rsplit("_", 1)[-1]
    return str(int(token))


def read_femto_txt(file_path):
    with open(file_path, "r", encoding="latin1") as file:
        lines = file.readlines()

    header_idx = next(
        i for i, line in enumerate(lines)
        if line.strip().startswith("Index")
    )

    df = pd.read_csv(
        file_path,
        sep="\t",
        header=header_idx,
        skiprows=[header_idx + 1],
        encoding="latin1",
        engine="python",
    )

    df.columns = df.columns.str.strip()

    columns = [
        "Contact Depth", "Hardness", "Stiffness", "Force A"
    ]

    missing = [col for col in columns if col not in df.columns]
    if missing:
        raise ValueError(
            f"Missing {missing} in {Path(file_path).name}"
        )

    for col in columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df[
        (df["Contact Depth"] > 0.020)
        & (df["Hardness"] > 1)
    ]

    return (
        df.dropna(subset=columns)
        .sort_values("Contact Depth")
        .reset_index(drop=True)
    )


# ------------------------------------------------------------
# Smoothing
# ------------------------------------------------------------

def smooth_series(y):
    y = np.asarray(y, dtype=float)
    n = len(y)

    if n < 6:
        return y

    window = max(MIN_WIN, int(n * 0.1))

    if window % 2 == 0:
        window += 1

    window = min(
        window,
        n - 1 if n % 2 == 0 else n,
    )

    if window <= POLYORDER or window < 3:
        return y

    median = pd.Series(y).rolling(
        window,
        center=True,
        min_periods=max(1, window // 2),
    ).median()

    median = median.bfill().ffill()

    return savgol_filter(
        median, window, POLYORDER, mode="interp"
    )


# ------------------------------------------------------------
# Load predictions
# ------------------------------------------------------------

def load_predictions():
    df = pd.read_excel(RESULTS_FILE)

    required = [
        "Test",
        "Class_0_mean",
        "Class_1_mean",
        "H_mean",
        "mutual_info",
    ]

    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing result columns: {missing}")

    df["Test"] = pd.to_numeric(df["Test"], errors="coerce")
    df = df.dropna(subset=["Test"])
    df["Test"] = df["Test"].astype(int).astype(str)

    for col in required[1:]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    valid = (
        df["Class_0_mean"] + df["Class_1_mean"]
    ).between(0.999, 1.001)

    df = df.loc[valid].copy()

    if SELECTED_TESTS is not None:
        selected = {str(int(t)) for t in SELECTED_TESTS}
        df = df.loc[df["Test"].isin(selected)]

    if df.empty:
        raise ValueError(
            "No valid tests found for the selected test IDs."
        )

    df = df.drop_duplicates(subset="Test", keep="last")

    print(f"Loaded predictions for {len(df)} tests.")
    return df.set_index("Test")


# ------------------------------------------------------------
# Curve quantities
# ------------------------------------------------------------

def get_curve_quantity(df, mode):
    depth_nm = df["Contact Depth"].to_numpy(dtype=float) * 1000

    if mode == "hardness":
        values = df["Hardness"].to_numpy(dtype=float) / 1000

    elif mode == "stiffness":
        values = df["Stiffness"].to_numpy(dtype=float) / 1e4

    elif mode == "s2_over_p":
        stiffness = df["Stiffness"].to_numpy(dtype=float)
        force = df["Force A"].to_numpy(dtype=float)

        valid = (
            np.isfinite(depth_nm)
            & np.isfinite(stiffness)
            & np.isfinite(force)
            & (force > 0)
        )

        depth_nm = depth_nm[valid]

        # S in N/m, P in µN.
        # The 1e-6 factor converts S²/P to N/µm².
        values = (
            stiffness[valid] ** 2 / force[valid]
        ) * 1e-6

    else:
        raise ValueError(f"Unknown mode: {mode}")

    return depth_nm, values


def make_normalization(values, column):
    if column in ("Class_0_mean", "Class_1_mean"):
        return Normalize(vmin=0.0, vmax=1.0)

    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]

    if finite.size == 0:
        return Normalize(vmin=0.0, vmax=1.0)

    minimum = float(finite.min())
    maximum = float(finite.max())

    if maximum <= minimum:
        maximum = minimum + 1e-12

    return Normalize(vmin=minimum, vmax=maximum)


# ------------------------------------------------------------
# Plot
# ------------------------------------------------------------

def plot_curves(files, predictions, mode, color_column):
    cmap, color_label, suffix = COLOR_CONFIG[color_column]
    ylabel, y_limits = CURVE_CONFIG[mode]

    norm = make_normalization(
        predictions[color_column], color_column
    )

    scalar_map = ScalarMappable(cmap=cmap, norm=norm)

    fig, ax = plt.subplots(figsize=FIGSIZE, dpi=DPI)
    plotted_tests = set()

    for file_path in files:
        test_id = get_test_id(file_path)

        if test_id not in predictions.index:
            continue

        color_value = predictions.at[test_id, color_column]

        if not np.isfinite(color_value):
            continue

        df = read_femto_txt(file_path)

        if df.empty:
            continue

        depth_nm, values = get_curve_quantity(df, mode)

        if len(values) < 6:
            continue

        smoothed = smooth_series(values)

        ax.plot(
            depth_nm,
            smoothed,
            color=scalar_map.to_rgba(color_value),
            alpha=LINE_ALPHA,
            lw=LINE_WIDTH,
        )

        plotted_tests.add(test_id)

    if not plotted_tests:
        plt.close(fig)
        print(
            f"No curves for {mode} colored by {color_column}. "
            "Check TXT filenames and Excel test IDs."
        )
        return

    ax.set_xlabel("Contact depth [nm]", fontsize=20)
    ax.set_ylabel(ylabel, fontsize=20)
    ax.set_xlim(*X_LIMITS_NM)

    if y_limits is not None:
        ax.set_ylim(*y_limits)

    ax.tick_params(axis="both", labelsize=18)
    ax.grid(False)

    colorbar = fig.colorbar(scalar_map, ax=ax)
    colorbar.set_label(color_label, fontsize=20)
    colorbar.ax.tick_params(labelsize=18)

    plt.tight_layout()

    if SAVE_FIGURES:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

        basename = f"{mode}_{suffix}"

        for extension in ("png", "pdf"):
            output_file = OUTPUT_DIR / f"{basename}.{extension}"
            fig.savefig(
                output_file,
                dpi=DPI,
                bbox_inches="tight",
            )
            print(f"Saved: {output_file}")

    print(
        f"{mode}, {color_column}: "
        f"{len(plotted_tests)} unique tests plotted."
    )


def main():
    predictions = load_predictions()
    files = sorted(DATA_DIR.glob("*.txt"))

    if not files:
        raise FileNotFoundError(
            f"No FemtoTools TXT files found in {DATA_DIR}"
        )

    for mode in CURVE_CONFIG:
        for color_column in COLOR_CONFIG:
            plot_curves(
                files, predictions, mode, color_column
            )

    plt.show()


if __name__ == "__main__":
    main()
