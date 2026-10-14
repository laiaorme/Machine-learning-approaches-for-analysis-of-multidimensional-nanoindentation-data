
"""
Visualize prediction uncertainty in the PCA–Random Forest model.

Plots entropy, probability variability across tree subsets,
and uncertainty differences between correct and incorrect predictions.
"""

from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


# ------------------------------------------------------------
# Project paths
# ------------------------------------------------------------

SCRIPT_DIR = Path(__file__).resolve().parent
RF_DIR = SCRIPT_DIR.parent
PIPELINES_DIR = RF_DIR.parent
PROJECT_ROOT = PIPELINES_DIR.parent


TEST_RESULTS_DIR = (
    PROJECT_ROOT / "Outputs" / "RF" / "test_set_results"
)

# ------------------------------------------------------------
# User config
# ------------------------------------------------------------

in_xlsx = TEST_RESULTS_DIR / "test_uncertainty.xlsx"
TOP_N = 15

df = pd.read_excel(in_xlsx)

# ------------------------------------------------------------
# 1. Entropy distribution
# ------------------------------------------------------------

plt.figure()
plt.hist(df["entropy"].values, bins=30)
plt.xlabel("Entropy (mean probability)")
plt.ylabel("Count")
plt.title("Uncertainty distribution (Entropy)")
plt.tight_layout()
plt.show()

# ------------------------------------------------------------
# 2. Probability interval width distribution
# ------------------------------------------------------------

plt.figure()
plt.hist(df["interval_width_class1"].values, bins=30)
plt.xlabel("Interval width (p95 - p05) for class 1")
plt.ylabel("Count")
plt.title("Uncertainty distribution (Interval width)")
plt.tight_layout()
plt.show()

# ------------------------------------------------------------
# 3. Mean probability vs. standard deviation
# ------------------------------------------------------------

plt.figure()
plt.scatter(
    df["p_class1_mean"].values,
    df["p_class1_std"].values
)
plt.xlabel("Mean P(class 1)")
plt.ylabel("STD P(class 1) across MC passes")
plt.title("Model variability vs. mean probability")
plt.tight_layout()
plt.show()

# ------------------------------------------------------------
# 4. Mean probability vs. entropy
# ------------------------------------------------------------

plt.figure()
plt.scatter(
    df["p_class1_mean"].values,
    df["entropy"].values
)
plt.xlabel("Mean P(class 1)")
plt.ylabel("Entropy")
plt.title("Prediction ambiguity vs. mean probability")
plt.tight_layout()
plt.show()

# ------------------------------------------------------------
# 5. Uncertainty in correct and incorrect predictions
# ------------------------------------------------------------

correct = (
    df["pred_label_mc"].values == df["true_label"].values
)

plt.figure()

plt.scatter(
    df.loc[correct, "p_class1_mean"],
    df.loc[correct, "interval_width_class1"],
    label="Correct"
)

plt.scatter(
    df.loc[~correct, "p_class1_mean"],
    df.loc[~correct, "interval_width_class1"],
    label="Incorrect"
)

plt.xlabel("Mean P(class 1)")
plt.ylabel("Interval width (p95 - p05)")
plt.title("Uncertainty in correct vs. incorrect predictions")
plt.legend()
plt.tight_layout()
plt.show()

# ------------------------------------------------------------
# 6. Most uncertain samples
# ------------------------------------------------------------

df_sorted = df.sort_values(
    "interval_width_class1",
    ascending=False
).head(TOP_N)

print("\nTop most uncertain samples:")

print(df_sorted[
    [
        "test_name",
        "true_label",
        "pred_label_mc",
        "p_class1_mean",
        "p_class1_std",
        "entropy",
        "interval_width_class1"
    ]
])
