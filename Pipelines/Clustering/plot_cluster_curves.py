
"""
Plot indentation curves colored by unsupervised cluster.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from matplotlib.cm import ScalarMappable
from matplotlib.colors import BoundaryNorm, ListedColormap
from scipy.signal import savgol_filter

from clustering_utils import DATA_DIR, OUTPUT_ROOT


# ------------------------------------------------------------
# User configuration
# ------------------------------------------------------------

METHOD = "KMeans"            # "KMeans" or "GMM"
EXPERIMENT = "curves_HE_PCA"  # "HE_only", "curves_HE_no_PCA", etc.

SELECTED_CLUSTERS = None     # Example: [0, 1, 2, 3]
SELECTED_TESTS = None        # Example: [569, 570, 571]

SHOW_TEST_LABELS = False

SAVE_FIGURES = True
SHOW_FIGURES = True


# ------------------------------------------------------------
# Plot configuration
# ------------------------------------------------------------

DEPTH_LIMITS_NM = (20, 100)

POLYORDER = 2
MIN_WINDOW = 51

HARDNESS_YLIM = (0, 50)
STIFFNESS_YLIM = None
S2P_YLIM = None

LINE_ALPHA = 0.2
LINE_WIDTH = 2
DPI = 300


# ------------------------------------------------------------
# Paths
# ------------------------------------------------------------

RUN_DIR = OUTPUT_ROOT / METHOD / EXPERIMENT

ASSIGNMENT_FILE = (
    RUN_DIR / f"cluster_assignments_mapE_{METHOD}.txt"
)

FIGURE_DIR = RUN_DIR / "figures" / "curves"


# ------------------------------------------------------------
# FemtoTools data reader
# ------------------------------------------------------------

def read_curve(file_path):
    """Read FemtoTools curves using the original plotting filters."""

    with open(file_path, encoding="latin1") as stream:
        lines = stream.readlines()

    header = next(
        (
            i for i, line in enumerate(lines)
            if line.strip().startswith("Index")
        ),
        None,
    )

    if header is None:
        return None

    frame = pd.read_csv(
        file_path,
        sep="\t",
        header=header,
        skiprows=[header + 1],
        encoding="latin1",
        engine="python",
    )

    frame.columns = (
        frame.columns.astype(str).str.strip()
    )

    required = [
        "Contact Depth",
        "Hardness",
        "Stiffness",
        "Force A",
    ]

    if any(col not in frame for col in required):
        return None

    for col in required:
        frame[col] = pd.to_numeric(
            frame[col], errors="coerce"
        )

    frame = frame.loc[
        (frame["Contact Depth"] > 0.020)
        & (frame["Hardness"] > 1)
    ]

    frame = (
        frame.dropna(subset=required)
        .sort_values("Contact Depth")
    )

    return frame if len(frame) >= 6 else None


# ------------------------------------------------------------
# Smoothing
# ------------------------------------------------------------

def smooth(values):
    values = np.asarray(values, dtype=float)
    n = len(values)

    if n < 6:
        return values

    window = max(
        MIN_WINDOW, int(n * 0.1)
    )

    if window % 2 == 0:
        window += 1

    max_window = (
        n if n % 2 else n - 1
    )

    window = min(window, max_window)

    if window <= POLYORDER:
        return values

    median = (
        pd.Series(values)
        .rolling(
            window,
            center=True,
            min_periods=max(1, window // 2),
        )
        .median()
        .bfill()
        .ffill()
        .to_numpy()
    )

    return savgol_filter(
        median,
        window,
        POLYORDER,
        mode="interp",
    )


def max_normalize(values):
    maximum = float(np.max(values))

    return (
        values / maximum
        if maximum != 0
        else np.zeros_like(values)
    )


# ------------------------------------------------------------
# Load cluster assignments
# ------------------------------------------------------------

def read_assignments():
    if not ASSIGNMENT_FILE.is_file():
        raise FileNotFoundError(
            f"Run the clustering script first: {ASSIGNMENT_FILE}"
        )

    assignments = pd.read_csv(
        ASSIGNMENT_FILE,
        sep="\t",
    )

    for col in ("test_num", "cluster"):
        assignments[col] = pd.to_numeric(
            assignments[col], errors="raise"
        ).astype(int)

    if assignments["test_num"].duplicated().any():
        raise ValueError(
            "Duplicate test_num values in cluster assignments"
        )

    if SELECTED_CLUSTERS is not None:
        assignments = assignments[
            assignments["cluster"].isin(
                SELECTED_CLUSTERS
            )
        ]

    if SELECTED_TESTS is not None:
        assignments = assignments[
            assignments["test_num"].isin(
                SELECTED_TESTS
            )
        ]

    if assignments.empty:
        raise ValueError(
            "No tests remain after cluster/test filters"
        )

    return assignments


# ------------------------------------------------------------
# Plot the six curve types
# ------------------------------------------------------------

def plot_six_curves(assignments):
    classes = sorted(
        assignments["cluster"].unique()
    )

    palette = (
        ["blue", "yellow", "black", "red"]
        if len(classes) == 4
        else [
            plt.get_cmap("tab10")(i % 10)
            for i in range(len(classes))
        ]
    )

    colors = dict(zip(classes, palette))

    colorscale = ListedColormap([
        colors[c] for c in classes
    ])

    boundaries = np.arange(
        -0.5, len(classes) + 0.5, 1
    )

    color_norm = BoundaryNorm(
        boundaries, colorscale.N
    )

    modes = {
        "hardness": (
            "Hardness [GPa]",
            HARDNESS_YLIM,
        ),
        "stiffness": (
            "Stiffness [N/m]",
            STIFFNESS_YLIM,
        ),
        "s2_over_p": (
            r"$S^2/P$ [N/$\mu$m$^2$]",
            S2P_YLIM,
        ),
        "hardness_normalized": (
            "Normalized hardness",
            (0, 1),
        ),
        "stiffness_normalized": (
            "Normalized stiffness",
            (0, 1),
        ),
        "s2_over_p_normalized": (
            r"Normalized $S^2/P$",
            (0, 1),
        ),
    }

    figures = {
        key: plt.subplots(
            figsize=(10, 7),
            dpi=DPI,
        )
        for key in modes
    }

    # Build a test ID -> TXT file lookup
    file_lookup = {}

    for file_path in DATA_DIR.glob("*.txt"):
        try:
            test_id = int(
                file_path.stem.rsplit("_", 1)[-1]
            )
        except ValueError:
            continue

        if test_id in file_lookup:
            raise ValueError(
                f"Duplicate curve files for test {test_id}"
            )

        file_lookup[test_id] = file_path

    plotted = 0

    for row in assignments.itertuples(index=False):
        path = file_lookup.get(
            int(row.test_num)
        )

        if path is None:
            print(
                f"[SKIP] No curve for test {row.test_num}"
            )
            continue

        df = read_curve(path)

        if df is None:
            continue

        depth = (
            df["Contact Depth"].to_numpy(dtype=float)
            * 1000
        )

        hardness = (
            df["Hardness"].to_numpy(dtype=float)
            / 1000
        )

        stiffness = (
            df["Stiffness"].to_numpy(dtype=float)
        )

        force_uN = (
            df["Force A"].to_numpy(dtype=float)
        )

        valid = (
            np.isfinite(depth)
            & np.isfinite(hardness)
            & np.isfinite(stiffness)
            & np.isfinite(force_uN)
            & (force_uN > 0)
        )

        if valid.sum() < 6:
            continue

        depth, hardness, stiffness, force_uN = (
            values[valid]
            for values in (
                depth,
                hardness,
                stiffness,
                force_uN,
            )
        )

        # S in N/m and P in micro-newtons.
        # Conversion gives S²/P in N/µm².
        s2_over_p = (
            stiffness ** 2
            / force_uN
            * 1e-6
        )

        smoothed = {
            "hardness": smooth(hardness),
            "stiffness": smooth(stiffness),
            "s2_over_p": smooth(s2_over_p),
        }

        smoothed["hardness_normalized"] = (
            max_normalize(smoothed["hardness"])
        )

        smoothed["stiffness_normalized"] = (
            max_normalize(smoothed["stiffness"])
        )

        smoothed["s2_over_p_normalized"] = (
            max_normalize(smoothed["s2_over_p"])
        )

        for key, series in smoothed.items():
            fig, ax = figures[key]

            ax.plot(
                depth,
                series,
                color=colors[row.cluster],
                lw=LINE_WIDTH,
                alpha=LINE_ALPHA,
            )

            if SHOW_TEST_LABELS:
                ax.text(
                    depth[-1],
                    series[-1],
                    str(row.test_num),
                    fontsize=8,
                )

        plotted += 1

    # Format and save all six figures
    for key, (fig, ax) in figures.items():
        ylabel, y_limits = modes[key]

        ax.set_xlabel(
            "Contact depth [nm]",
            fontsize=20,
        )
        ax.set_ylabel(
            ylabel,
            fontsize=20,
        )
        ax.set_xlim(*DEPTH_LIMITS_NM)

        if y_limits is not None:
            ax.set_ylim(*y_limits)

        ax.tick_params(labelsize=18)

        colorbar = fig.colorbar(
            ScalarMappable(
                norm=color_norm,
                cmap=colorscale,
            ),
            ax=ax,
            ticks=np.arange(len(classes)),
            boundaries=boundaries,
        )

        colorbar.ax.set_yticklabels([
            str(c) for c in classes
        ])

        colorbar.set_label(
            "Cluster",
            fontsize=18,
        )

        fig.tight_layout()

        if SAVE_FIGURES:
            FIGURE_DIR.mkdir(
                parents=True,
                exist_ok=True,
            )

            fig.savefig(
                FIGURE_DIR / f"{key}.png",
                dpi=DPI,
                bbox_inches="tight",
            )

        if not SHOW_FIGURES:
            plt.close(fig)

    print(
        f"Plotted {plotted} tests. "
        f"Figures: {FIGURE_DIR}"
    )

    if SHOW_FIGURES:
        plt.show()


# ------------------------------------------------------------
# Main
# ------------------------------------------------------------

def main():
    assignments = read_assignments()
    plot_six_curves(assignments)


if __name__ == "__main__":
    main()
