
"""
Plot CNN training and validation metrics across epochs.
"""

from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

# ------------------------------------------------------------
# Project paths
# ------------------------------------------------------------

SCRIPT_DIR = Path(__file__).resolve().parent
CNN_DIR = SCRIPT_DIR.parent
PIPELINES_DIR = CNN_DIR.parent
PROJECT_ROOT = PIPELINES_DIR.parent

METRICS_FILE = (
    PROJECT_ROOT / "Outputs" / "CNN"
    / "test_set_results" / "metrics_CNN.xlsx"
)

# ------------------------------------------------------------
# Load training metrics
# ------------------------------------------------------------

df = pd.read_excel(METRICS_FILE)

# ------------------------------------------------------------
# Plot metrics
# ------------------------------------------------------------

plt.figure(figsize=(14, 8))

# Accuracy
plt.subplot(2, 2, 1)
plt.plot(
    df["epoch"],
    df["training_accuracy"],
    label="Training Accuracy",
)
plt.plot(
    df["epoch"],
    df["validation_accuracy"],
    label="Validation Accuracy",
)
plt.xlabel("Epoch")
plt.ylabel("Accuracy (%)")
plt.title("Training and Validation Accuracy")
plt.legend()

# Training loss
plt.subplot(2, 2, 2)
plt.plot(
    df["epoch"],
    df["training_loss"],
    label="Training Loss",
)
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training Loss")
plt.legend()

# Precision
plt.subplot(2, 2, 3)
plt.plot(
    df["epoch"],
    df["validation_precision"],
    label="Validation Precision",
)
plt.xlabel("Epoch")
plt.ylabel("Precision (%)")
plt.title("Validation Precision")
plt.legend()

# Recall and F1-score
plt.subplot(2, 2, 4)
plt.plot(
    df["epoch"],
    df["validation_recall"],
    label="Validation Recall",
)
plt.plot(
    df["epoch"],
    df["validation_f1"],
    label="Validation F1-Score",
)
plt.xlabel("Epoch")
plt.ylabel("Score (%)")
plt.title("Validation Recall and F1-Score")
plt.legend()

plt.tight_layout()
plt.show()
