"""Plot Map-E CNN prediction maps using experimental XY coordinates."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, Normalize


# ------------------------------------------------------------
# Paths
# ------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[4]

GRID_FILE = PROJECT_ROOT / "Data" / "slice_mapE.txt"

RESULTS_FILE = (
    PROJECT_ROOT
    / "Outputs"
    / "CNN"
    / "map_E_predictions"
    / "Results_mapE_MC_logits.xlsx"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "Outputs"
    / "CNN"
    / "map_E_predictions"
    / "figures"
    / "maps"
)


# ------------------------------------------------------------
# User configuration
# ------------------------------------------------------------

SELECTED_PLOTS = [
    "Confidence_mean",
    "Class_0_mean",
    "Class_1_mean",
    "H_mean",
    "mutual_info",

    # Optional experimental-property maps:
    # "HARDNESS_GPa",
    # "MODULUS_GPa",
]

PIXEL_SIZE = 300
FIGSIZE = (10, 10)
DPI = 600

ANNOTATE_IDS = False
INVERT_AXES = False
SAVE_FIGURES = True

COLOR_NAN = "white"


# ------------------------------------------------------------
# Colormaps
# ------------------------------------------------------------

CMAP_CONF = LinearSegmentedColormap.from_list(
    "confidence", ["silver", "tab:green"]
)

CMAP_CLASS0 = LinearSegmentedColormap.from_list(
    "binder", ["silver", "tab:blue"]
)

CMAP_CLASS1 = LinearSegmentedColormap.from_list(
    "wc",
    [
        (0.0, "royalblue"),
        (0.5, "#3f3f3f"),
        (1.0, "tomato"),
    ],
)

CMAP_STD = LinearSegmentedColormap.from_list(
    "std", ["silver", "tab:red"]
)

CMAP_INFO = LinearSegmentedColormap.from_list(
    "information", ["purple", "silver"]
)

CMAP_PROPERTY = plt.get_cmap("viridis")


# ------------------------------------------------------------
# Plot configuration
# ------------------------------------------------------------

PLOT_CONFIG = {
    "Confidence_mean": {
        "title": "Predicted confidence (MC mean)",
        "cmap": CMAP_CONF,
        "fixed_norm": True,
        "filename": "ConfidenceMean",
    },
    "Class_0_mean": {
        "title": "Binder probability (MC mean)",
        "cmap": CMAP_CLASS0,
        "fixed_norm": True,
        "filename": "Class0Mean",
    },
    "Class_1_mean": {
        "title": "WC probability (MC mean)",
        "cmap": CMAP_CLASS1,
        "fixed_norm": True,
        "filename": "Class1Mean",
    },
    "Class_0_std": {
        "title": "Binder probability (MC std)",
        "cmap": CMAP_STD,
        "fixed_norm": False,
        "filename": "Class0Std",
    },
    "Class_1_std": {
        "title": "WC probability (MC std)",
        "cmap": CMAP_STD,
        "fixed_norm": False,
        "filename": "Class1Std",
    },
    "H_mean": {
        "title": "Predictive entropy",
        "cmap": CMAP_INFO,
        "fixed_norm": False,
        "filename": "PredictiveEntropy",
    },
    "mean_H": {
        "title": "Mean entropy across MC passes",
        "cmap": CMAP_INFO,
        "fixed_norm": False,
        "filename": "MeanEntropy",
    },
    "mutual_info": {
        "title": "Mutual information",
        "cmap": CMAP_INFO,
        "fixed_norm": False,
        "filename": "MutualInformation",
    },
    "HARDNESS_GPa": {
        "title": "Experimental hardness [GPa]",
        "cmap": CMAP_PROPERTY,
        "fixed_norm": False,
        "filename": "ExperimentalHardness",
    },
    "MODULUS_GPa": {
        "title": "Experimental elastic modulus [GPa]",
        "cmap": CMAP_PROPERTY,
        "fixed_norm": False,
        "filename": "ExperimentalModulus",
    },
}


CNN_METRIC_COLUMNS = [
    "Confidence_mean",
    "Class_0_mean",
    "Class_1_mean",
    "Class_0_std",
    "Class_1_std",
    "H_mean",
    "mean_H",
    "mutual_info",
]


# ------------------------------------------------------------
# Mapping: experimental grid + CNN predictions
# ------------------------------------------------------------

def load_map_data():
    """
    Join experimental Map-E properties and CNN predictions by test ID.

    slice_mapE.txt:
        TestID, X, Y, DEPTH, STIFFNESS, HARDNESS, MODULUS

    CNN results:
        Test, Class_0_mean, Class_1_mean, H_mean, etc.

    X and Y are in micrometers.
    HARDNESS and MODULUS are converted from MPa to GPa.
    """

    # Load experimental map
    grid = pd.read_csv(GRID_FILE, sep="\t")
    grid.columns = grid.columns.str.strip()

    grid_required = [
        "TestID",
        "X",
        "Y",
        "HARDNESS",
        "MODULUS",
    ]

    missing = [
        col for col in grid_required
        if col not in grid.columns
    ]

    if missing:
        raise ValueError(
            f"Missing columns in slice_mapE.txt: {missing}"
        )

    # Load CNN predictions
    results = pd.read_excel(RESULTS_FILE)
    results.columns = results.columns.str.strip()

    results_required = [
        "Test",
        "Class_0_mean",
        "Class_1_mean",
    ]

    missing = [
        col for col in results_required
        if col not in results.columns
    ]

    if missing:
        raise ValueError(
            f"Missing columns in CNN results: {missing}"
        )

    # Normalize test identifiers
    grid["TestID"] = pd.to_numeric(
        grid["TestID"], errors="coerce"
    ).astype("Int64")

    results["Test"] = pd.to_numeric(
        results["Test"], errors="coerce"
    ).astype("Int64")

    # Convert experimental quantities to numeric
    for col in ["X", "Y", "HARDNESS", "MODULUS"]:
        grid[col] = pd.to_numeric(
            grid[col], errors="coerce"
        )

    grid = grid.dropna(
        subset=["TestID", "X", "Y"]
    ).copy()

    results = results.dropna(
        subset=["Test"]
    ).copy()

    # Protect against duplicated test IDs
    if grid["TestID"].duplicated().any():
        raise ValueError(
            "Duplicated TestID values in experimental grid."
        )

    if results["Test"].duplicated().any():
        raise ValueError(
            "Duplicated Test values in CNN predictions."
        )

    # Convert MPa to GPa
    grid["HARDNESS_GPa"] = grid["HARDNESS"] / 1000.0
    grid["MODULUS_GPa"] = grid["MODULUS"] / 1000.0

    # Join by test number
    merged = grid.merge(
        results,
        left_on="TestID",
        right_on="Test",
        how="left",
        validate="one_to_one",
        indicator=True,
    )

    unmatched = merged["_merge"] != "both"

    if unmatched.any():
        missing_ids = merged.loc[
            unmatched, "TestID"
        ].tolist()

        raise ValueError(
            "Some experimental tests have no CNN result: "
            f"{missing_ids[:20]}"
        )

    merged = merged.drop(columns="_merge")

    # Original inference exports zero probabilities for
    # tests without a valid prediction.
    p0 = pd.to_numeric(
        merged["Class_0_mean"], errors="coerce"
    )

    p1 = pd.to_numeric(
        merged["Class_1_mean"], errors="coerce"
    )

    valid_predictions = (
        p0 + p1
    ).between(0.999, 1.001)

    # Mask invalid CNN outputs, but retain experimental
    # coordinates, hardness and modulus for these tests.
    for col in CNN_METRIC_COLUMNS:
        if col in merged.columns:
            merged[col] = pd.to_numeric(
                merged[col], errors="coerce"
            )

            merged.loc[
                ~valid_predictions, col
            ] = np.nan

    print(f"Experimental positions: {len(grid)}")
    print(f"Matched CNN results: {len(merged)}")
    print(
        f"Valid CNN predictions: "
        f"{valid_predictions.sum()}"
    )
    print(
        f"Invalid CNN predictions: "
        f"{(~valid_predictions).sum()}"
    )

    return merged


# ------------------------------------------------------------
# Plot spatial map
# ------------------------------------------------------------

def plot_spatial_map(df, column):
    config = PLOT_CONFIG[column]

    values = pd.to_numeric(
        df[column], errors="coerce"
    ).to_numpy(dtype=float)

    x = df["X"].to_numpy(dtype=float)
    y = df["Y"].to_numpy(dtype=float)

    valid = np.isfinite(values)

    norm = (
        Normalize(vmin=0.0, vmax=1.0)
        if config["fixed_norm"]
        else None
    )

    fig, ax = plt.subplots(figsize=FIGSIZE)

    # No prediction / missing property
    if (~valid).any():
        ax.scatter(
            x[~valid],
            y[~valid],
            c=COLOR_NAN,
            s=PIXEL_SIZE,
            marker="s",
            linewidths=0,
        )

    # Valid values
    if valid.any():
        scatter = ax.scatter(
            x[valid],
            y[valid],
            c=values[valid],
            cmap=config["cmap"],
            norm=norm,
            s=PIXEL_SIZE,
            marker="s",
            linewidths=0,
        )

        colorbar = fig.colorbar(
            scatter,
            ax=ax,
            orientation="horizontal",
            pad=0.08,
            fraction=0.046,
            location="top",
        )

        colorbar.ax.set_title(
            config["title"],
            fontsize=18,
            pad=10,
        )
        colorbar.ax.tick_params(labelsize=16)

    else:
        ax.set_title(config["title"])

    # Axes
    ax.set_aspect("equal")
    ax.set_xlabel("X Position [µm]", fontsize=20)
    ax.set_ylabel("Y Position [µm]", fontsize=20)
    ax.tick_params(labelsize=18)

    if INVERT_AXES:
        ax.invert_xaxis()
        ax.invert_yaxis()

    # Optional IDs
    if ANNOTATE_IDS:
        for xi, yi, test_id in zip(
            x, y, df["TestID"]
        ):
            ax.text(
                xi,
                yi,
                str(test_id),
                ha="center",
                va="center",
                fontsize=3,
                color="black",
            )

    plt.tight_layout()

    # Save
    if SAVE_FIGURES:
        OUTPUT_DIR.mkdir(
            parents=True, exist_ok=True
        )

        output_file = (
            OUTPUT_DIR
            / f"{config['filename']}_Map-E.png"
        )

        fig.savefig(
            output_file,
            dpi=DPI,
            bbox_inches="tight",
        )

        print(f"Saved: {output_file}")

    return fig


# ------------------------------------------------------------
# Main
# ------------------------------------------------------------

def main():
    merged = load_map_data()

    for column in SELECTED_PLOTS:
        if column not in PLOT_CONFIG:
            print(f"Unknown plot: {column}")
            continue

        if column not in merged.columns:
            print(f"Missing column: {column}")
            continue

        plot_spatial_map(merged, column)

    plt.show()


if __name__ == "__main__":
    main()
