
"""
Generate GASF images from labeled nanoindentation curves.

Reads hardness and stiffness measurements from FemtoTools TXT files,
applies depth filtering and optional Savitzky-Golay smoothing,
and saves images organized by class and curve type.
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
LABELS_FILE = DATA_DIR / "training_labels.xlsx"

OUTPUT_DIR = (
    PROJECT_ROOT / "Outputs" / "CNN"
    / "generated_images" / "Train_generated_images"
)

# ------------------------------------------------------------
# User config
# ------------------------------------------------------------

DO_SMOOTH = True
SMOOTH_CURVES = {"Hardness", "Stiffness"}
TARGET_CURVES = ["Hardness", "Stiffness"]

GAF_METHOD = "summation"

POLYORDER = 3
MAX_WINDOW = 51

# Contact-depth windows in micrometers (strict inequalities).
# Hardness and stiffness: every point above 10 nm contact depth, up to the
# maximum depth reached by the indent (no upper limit; Methods 3.1).
DEPTH_WINDOWS = {
    "Load": (0.005, 0.1),
    "Hardness": (0.01, float("inf")),
    "Stiffness": (0.01, float("inf")),
}

# ------------------------------------------------------------
# GAF transformation
# ------------------------------------------------------------

def transform_gaf(series, method="summation"):
    """Normalize a curve to [-1, 1] and compute its GAF image."""

    arr = np.asarray(series, dtype=float)
    rng = arr.max() - arr.min()

    arr = (
        np.zeros_like(arr)
        if rng == 0
        else 2 * (arr - arr.min()) / rng - 1
    )

    gaf = GramianAngularField(method=method)
    return gaf.fit_transform(arr.reshape(1, -1))[0]


# ------------------------------------------------------------
# Curve smoothing
# ------------------------------------------------------------

def sg_filter(y, n):
    """Apply Savitzky-Golay smoothing with an odd window."""

    if n < POLYORDER + 3:
        return np.asarray(y, dtype=float)

    window = min(MAX_WINDOW, n if n % 2 else n - 1)
    window = max(window, POLYORDER + 2)

    if window % 2 == 0:
        window -= 1

    return savgol_filter(y, window, POLYORDER)


def maybe_smooth(curve_name, y):
    """Smooth selected curves when smoothing is enabled."""

    y = np.asarray(y, dtype=float)

    if DO_SMOOTH and curve_name in SMOOTH_CURVES:
        return sg_filter(y, len(y))

    return y


# ------------------------------------------------------------
# Find experimental TXT files
# ------------------------------------------------------------

def files_for_test(map_dir, test_num):
    """Find TXT files matching an indentation test number."""

    hits = []

    for file_path in map_dir.glob("*.txt"):
        last_part = file_path.stem.rsplit("_", 1)[-1]

        try:
            if int(last_part) == int(test_num):
                hits.append(file_path)
        except ValueError:
            continue

    return sorted(hits)


# ------------------------------------------------------------
# Main workflow
# ------------------------------------------------------------

def main():

    # Load labeled indentation tests
    labels_df = pd.read_excel(LABELS_FILE)

    parts = labels_df["test_name"].str.extract(
        r"^(?P<map>Map-[^_]+)_Test(?P<num>\d+)$"
    )

    if parts.isnull().any().any():
        bad = labels_df.loc[
            parts.isnull().any(axis=1), "test_name"
        ].tolist()

        raise ValueError(f"Invalid test names: {bad}")

    labels_df = pd.concat([labels_df, parts], axis=1)
    labels_df["num"] = labels_df["num"].astype(int)

    # Select valid curve types
    valid_curves = {"Hardness", "Stiffness", "Load"}
    selected_curves = [
        curve for curve in TARGET_CURVES
        if curve in valid_curves
    ]

    if not selected_curves:
        raise ValueError(
            "TARGET_CURVES must contain at least one valid curve."
        )

    # --------------------------------------------------------
    # Generate GAF images for each labeled indentation
    # --------------------------------------------------------

    for _, row in labels_df.iterrows():

        map_name = row["map"]
        test_num = int(row["num"])
        label_str = str(row["label"])

        map_dir = DATA_DIR / map_name
        files = files_for_test(map_dir, test_num)

        if not files:
            print(
                f"[WARN] No TXT for {map_name}_Test{test_num} "
                f"in {map_dir}"
            )
            continue

        dfs = []

        for file_path in files:

            df = pd.read_csv(
                file_path,
                sep="\t",
                skiprows=[0, 1, 3],
                engine="python",
                encoding="latin1",
            )

            required = {
                "Contact Depth",
                "Hardness",
                "Stiffness",
                "Force A",
            }

            missing = [
                col for col in required
                if col not in df.columns
            ]

            if missing:
                print(
                    f"[WARN] Missing {missing} "
                    f"in {file_path.name}. Skipped."
                )
                continue

            for col in required:
                df[col] = pd.to_numeric(
                    df[col], errors="coerce"
                )

            # Remove invalid measurements
            df = df.dropna(subset=list(required))

            # Apply original measurement filters
            df = df[
                (df["Hardness"] >= 1)
                & (df["Stiffness"] >= 1)
                & (df["Force A"] >= 1)
            ]

            if not df.empty:
                dfs.append(df)

        if not dfs:
            print(
                f"[WARN] Empty data after filtering: "
                f"{map_name}_Test{test_num}"
            )
            continue

        # Combine and sort measurements by contact depth
        df = pd.concat(
            dfs, ignore_index=True
        ).sort_values("Contact Depth")

        depth = df["Contact Depth"].to_numpy()

        # ----------------------------------------------------
        # Extract and smooth each selected curve
        # ----------------------------------------------------

        series_map = {}

        for curve in selected_curves:

            depth_min, depth_max = DEPTH_WINDOWS[curve]

            mask = (
                (depth > depth_min)
                & (depth < depth_max)
            )

            if curve == "Load":
                y = df.loc[mask, "Force A"].to_numpy()

            elif curve == "Hardness":
                y = df.loc[mask, "Hardness"].to_numpy()

            else:
                y = df.loc[mask, "Stiffness"].to_numpy()

            if y.size == 0:
                print(
                    f"[WARN] No points in {depth_min}-{depth_max} "
                    f"for {curve} at {map_name}_Test{test_num}"
                )
                continue

            series_map[curve] = maybe_smooth(curve, y)

        # ----------------------------------------------------
        # Generate and save GAF images
        # ----------------------------------------------------

        for curve in selected_curves:

            if curve not in series_map:
                print(
                    f"[WARN] Curve '{curve}' unavailable "
                    f"for {map_name}_Test{test_num}"
                )
                continue

            image = transform_gaf(
                series_map[curve],
                method=GAF_METHOD,
            )

            save_dir = OUTPUT_DIR / label_str / curve
            save_dir.mkdir(parents=True, exist_ok=True)

            file_name = (
                f"{map_name}_Test{test_num}_{label_str}.png"
            )

            plt.figure(figsize=(5, 5))
            plt.imshow(
                image, cmap="viridis", origin="upper"
            )
            plt.axis("off")

            plt.savefig(
                save_dir / file_name,
                bbox_inches="tight",
                pad_inches=0,
            )

            plt.close()

    print(f"Images saved to: {OUTPUT_DIR}")
    print("Done.")


if __name__ == "__main__":
    main()
