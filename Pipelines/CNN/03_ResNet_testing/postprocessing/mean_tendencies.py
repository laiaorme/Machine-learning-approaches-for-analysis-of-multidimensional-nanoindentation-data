
"""Plot mean hardness curves for binder and WC after MC uncertainty filtering."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter


# ------------------------------------------------------------
# Paths
# ------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[4]

DATA_DIR = PROJECT_ROOT / "Data" / "Map-E"

RESULTS_FILE = (
    PROJECT_ROOT / "Outputs" / "CNN" / "map_E_predictions"
    / "Results_mapE_MC_filtered.xlsx"
)

OUTPUT_DIR = (
    PROJECT_ROOT / "Outputs" / "CNN" / "map_E_predictions"
    / "figures" / "mean_curves"
)


# ------------------------------------------------------------
# Configuration
# ------------------------------------------------------------

POLYORDER = 2
MIN_WIN = 51

DEPTH_MIN_NM = 20
DEPTH_MAX_NM = 100
N_DEPTH_POINTS = 300

COLOR_0 = "tab:blue"
COLOR_1 = "tab:orange"

# True preserves the original np.interp endpoint behavior.
# False excludes unsupported depths from the mean calculation.
EXTRAPOLATE_EDGES = True

SAVE_FIGURE = True
DPI = 300


# ------------------------------------------------------------
# FemtoTools reader
# ------------------------------------------------------------

def get_test_id(file_path):
    return str(int(Path(file_path).stem.rsplit("_", 1)[-1]))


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

    for col in ("Contact Depth", "Hardness"):
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df[
        (df["Contact Depth"] > 0.020)
        & (df["Hardness"] > 1)
    ]

    return (
        df.dropna(subset=["Contact Depth", "Hardness"])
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
# Classification
# ------------------------------------------------------------

def load_class_assignments():
    df = pd.read_excel(RESULTS_FILE)

    required = ["Test", "Class_0_mean"]

    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    df["Test"] = pd.to_numeric(df["Test"], errors="coerce")
    df["Class_0_mean"] = pd.to_numeric(
        df["Class_0_mean"], errors="coerce"
    )

    df = df.dropna(subset=required)

    assignments = {}

    for _, row in df.iterrows():
        test_id = str(int(row["Test"]))

        # Preserve the original decision rule.
        assignments[test_id] = (
            0 if row["Class_0_mean"] > 0.5 else 1
        )

    print(f"Loaded {len(assignments)} test assignments.")
    return assignments


# ------------------------------------------------------------
# Construct mean curves
# ------------------------------------------------------------

def build_mean_curves(assignments):
    depth_grid = np.linspace(
        DEPTH_MIN_NM, DEPTH_MAX_NM, N_DEPTH_POINTS
    )

    curves_by_class = {0: [], 1: []}
    extrapolated_at_100 = {0: 0, 1: 0}

    for file_path in sorted(DATA_DIR.glob("*.txt")):
        test_id = get_test_id(file_path)

        if test_id not in assignments:
            continue

        cls = assignments[test_id]
        df = read_femto_txt(file_path)

        if df.empty:
            continue

        depth_nm = (
            df["Contact Depth"].to_numpy(dtype=float) * 1000
        )

        hardness_gpa = (
            df["Hardness"].to_numpy(dtype=float) / 1000
        )

        valid = (
            np.isfinite(depth_nm)
            & np.isfinite(hardness_gpa)
        )

        if valid.sum() < 6:
            continue

        depth_nm = depth_nm[valid]
        hardness_gpa = hardness_gpa[valid]

        hardness_smoothed = smooth_series(hardness_gpa)

        inside = (
            (depth_nm >= DEPTH_MIN_NM)
            & (depth_nm <= DEPTH_MAX_NM)
        )

        if inside.sum() < 6:
            continue

        depth_nm = depth_nm[inside]
        hardness_smoothed = np.asarray(
            hardness_smoothed
        )[inside]

        if depth_nm.max() < DEPTH_MAX_NM:
            extrapolated_at_100[cls] += 1

        if EXTRAPOLATE_EDGES:
            # Original behavior: np.interp extends endpoint values.
            interpolated = np.interp(
                depth_grid, depth_nm, hardness_smoothed
            )
        else:
            interpolated = np.interp(
                depth_grid,
                depth_nm,
                hardness_smoothed,
                left=np.nan,
                right=np.nan,
            )

        curves_by_class[cls].append(interpolated)

    return depth_grid, curves_by_class, extrapolated_at_100


def calculate_mean_std(curves):
    arr = np.vstack(curves)

    if EXTRAPOLATE_EDGES:
        return arr.mean(axis=0), arr.std(axis=0)

    mean = np.full(arr.shape[1], np.nan)
    std = np.full(arr.shape[1], np.nan)

    for i in range(arr.shape[1]):
        valid = arr[:, i][np.isfinite(arr[:, i])]

        if valid.size:
            mean[i] = valid.mean()
            std[i] = valid.std()

    return mean, std


# ------------------------------------------------------------
# Plot
# ------------------------------------------------------------

def main():
    assignments = load_class_assignments()

    depth_grid, curves_by_class, extrapolated = (
        build_mean_curves(assignments)
    )

    fig, ax = plt.subplots(figsize=(9, 6), dpi=DPI)

    for cls, name, color in (
        (0, "Binder", COLOR_0),
        (1, "WC", COLOR_1),
    ):
        curves = curves_by_class[cls]

        if not curves:
            print(f"{name}: no curves available.")
            continue

        mean, std = calculate_mean_std(curves)

        ax.plot(
            depth_grid, mean,
            color=color,
            linewidth=2.5,
            label=name,
        )

        ax.fill_between(
            depth_grid,
            mean - std,
            mean + std,
            color=color,
            alpha=0.25,
            linewidth=0,
        )

        # The last grid point corresponds to 100 nm.
        values_100 = np.array(
            [curve[-1] for curve in curves],
            dtype=float,
        )
        values_100 = values_100[np.isfinite(values_100)]

        print(f"\n{name} (Class {cls})")
        print(f"Number of curves: {len(curves)}")

        if values_100.size:
            print(
                f"Hardness at 100 nm: "
                f"{values_100.mean():.4f} +/- "
                f"{values_100.std():.4f} GPa "
                f"(n={values_100.size})"
            )
        else:
            print("No valid measurements at 100 nm.")

        if extrapolated[cls]:
            print(
                f"Warning: {extrapolated[cls]} curves "
                "do not reach 100 nm."
            )

    ax.set_xlabel("Contact depth [nm]", fontsize=20)
    ax.set_ylabel("Hardness [GPa]", fontsize=20)
    ax.set_xlim(DEPTH_MIN_NM, DEPTH_MAX_NM)
    ax.tick_params(labelsize=18)
    ax.legend(fontsize=16, frameon=False)

    plt.tight_layout()

    if SAVE_FIGURE:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

        for extension in ("png", "pdf"):
            out_file = OUTPUT_DIR / f"mean_hardness_Map-E.{extension}"
            fig.savefig(out_file, dpi=DPI, bbox_inches="tight")
            print(f"Saved: {out_file}")

    plt.show()


if __name__ == "__main__":
    main()
