
"""Filter Map-E CNN predictions using uncertainty criteria."""

from pathlib import Path

import pandas as pd


# ------------------------------------------------------------
# Paths
# ------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[4]
RESULTS_DIR = PROJECT_ROOT / "Outputs" / "CNN" / "map_E_predictions"

INPUT_FILE = RESULTS_DIR / "Results_mapE_MC_logits.xlsx"
OUTPUT_FILE = RESULTS_DIR / "Results_mapE_MC_filtered.xlsx"


# ------------------------------------------------------------
# Filter thresholds
# ------------------------------------------------------------

MAX_PREDICTIVE_ENTROPY = 0.3000
MAX_MUTUAL_INFORMATION = 0.001
MAX_MEAN_ENTROPY = 0.3000

REQUIRE_ACCEPTED = False


def main():
    df = pd.read_excel(INPUT_FILE)

    required = [
        "Class_0_mean",
        "Class_1_mean",
        "H_mean",
        "mutual_info",
        "mean_H",
    ]

    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    for col in required:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Valid predictions have class probabilities summing to one.
    # Invalid tests in the original inference output have 0 + 0.
    probability_sum = df["Class_0_mean"] + df["Class_1_mean"]

    valid = probability_sum.between(0.999, 1.001)

    uncertainty_filter = (
        (df["H_mean"] < MAX_PREDICTIVE_ENTROPY)
        & (df["mutual_info"] <= MAX_MUTUAL_INFORMATION)
        & (df["mean_H"] < MAX_MEAN_ENTROPY)
    )

    mask = valid & uncertainty_filter

    if REQUIRE_ACCEPTED:
        if "Accepted" not in df.columns:
            raise ValueError("Missing column: Accepted")
        mask &= pd.to_numeric(
            df["Accepted"], errors="coerce"
        ).eq(1)

    filtered_df = df.loc[mask].copy()

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    filtered_df.to_excel(OUTPUT_FILE, index=False)

    print(f"Original tests: {len(df)}")
    print(f"Tests with valid predictions: {valid.sum()}")
    print(f"Tests passing the filter: {len(filtered_df)}")
    print(f"Saved: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
