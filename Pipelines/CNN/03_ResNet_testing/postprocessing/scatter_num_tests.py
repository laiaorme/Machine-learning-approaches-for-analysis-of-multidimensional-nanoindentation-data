
"""Plot the Map-E indentation positions and test identifiers."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


# ------------------------------------------------------------
# Configuration
# ------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[4]

GRID_FILE = PROJECT_ROOT / "Data" / "slice_mapE.txt"
OUTPUT_DIR = (
    PROJECT_ROOT / "Outputs" / "CNN" / "map_E_predictions"
    / "figures" / "test_ids"
)

FIGSIZE = (10, 10)
DPI = 300
PIXEL_SIZE = 500
TEXT_SIZE = 10
INVERT_AXES = False
SAVE_FIGURE = True


def main():
    grid = pd.read_csv(GRID_FILE, sep="\t")
    grid.columns = grid.columns.str.strip()

    id_col = next(
        (c for c in ("Test", "TestID", "TestName") if c in grid.columns),
        None,
    )

    if id_col is None:
        raise ValueError("No test ID column found in the grid.")

    if not {"X", "Y"}.issubset(grid.columns):
        raise ValueError("The grid must contain X and Y columns.")

    grid["X"] = pd.to_numeric(grid["X"], errors="coerce")
    grid["Y"] = pd.to_numeric(grid["Y"], errors="coerce")
    grid = grid.dropna(subset=["X", "Y", id_col])

    def format_id(value):
        try:
            numeric = float(value)
            if numeric.is_integer():
                return str(int(numeric))
        except (ValueError, TypeError):
            pass
        return str(value).strip()

    ids = grid[id_col].map(format_id)

    fig, ax = plt.subplots(figsize=FIGSIZE, dpi=DPI)

    ax.scatter(
        grid["X"],
        grid["Y"],
        s=PIXEL_SIZE,
        marker="s",
        facecolors="white",
        edgecolors="white",
        linewidths=0.1,
    )

    for x, y, test_id in zip(grid["X"], grid["Y"], ids):
        ax.text(
            x, y, test_id,
            ha="center",
            va="center",
            fontsize=TEXT_SIZE,
            color="black",
            fontweight="bold",
        )

    ax.set_aspect("equal")
    ax.set_xlabel("X Position [µm]", fontsize=20)
    ax.set_ylabel("Y Position [µm]", fontsize=20)
    ax.tick_params(labelsize=18)

    if INVERT_AXES:
        ax.invert_xaxis()
        ax.invert_yaxis()

    plt.tight_layout()

    if SAVE_FIGURE:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        out_file = OUTPUT_DIR / "TestID_map_Map-E.png"
        fig.savefig(out_file, dpi=DPI, bbox_inches="tight")
        print(f"Saved: {out_file}")

    plt.show()


if __name__ == "__main__":
    main()
