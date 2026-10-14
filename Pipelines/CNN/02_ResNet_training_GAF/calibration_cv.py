
"""
Compare probability calibration methods for the CNN classifier.

Evaluates uncalibrated probabilities, temperature scaling,
Platt scaling, and isotonic regression using cross-validation.

Saves out-of-fold probabilities and comparison plots.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import (
    roc_auc_score,
    accuracy_score,
    f1_score,
    confusion_matrix,
)
from scipy.stats import gaussian_kde

# ------------------------------------------------------------
# Project paths
# ------------------------------------------------------------

SCRIPT_DIR = Path(__file__).resolve().parent
CNN_DIR = SCRIPT_DIR.parent
PIPELINES_DIR = CNN_DIR.parent
PROJECT_ROOT = PIPELINES_DIR.parent

TEST_RESULTS_DIR = (
    PROJECT_ROOT / "Outputs" / "CNN" / "test_set_results"
)

IN_FILE = (
    TEST_RESULTS_DIR / "testsplit_outputs_logits_probs.xlsx"
)

OUT_DIR = TEST_RESULTS_DIR / "calibration_cv"

# ------------------------------------------------------------
# User config
# ------------------------------------------------------------

N_SPLITS = 5
RANDOM_STATE = 42

LOGT_MIN = np.log(0.05)
LOGT_MAX = np.log(50.0)
LOGT_STEPS = 400


# ------------------------------------------------------------
# Probability transformations
# ------------------------------------------------------------

def sigmoid(x):
    x = np.asarray(x, dtype=float)
    return 1.0 / (1.0 + np.exp(-x))


def z_from_logits(logit0, logit1):
    return (
        np.asarray(logit1, dtype=float)
        - np.asarray(logit0, dtype=float)
    )


def p_temperature_from_logits(logit0, logit1, T):
    z = z_from_logits(logit0, logit1) / float(T)
    return sigmoid(z)


def nll_from_p(y, p):
    """Calculate binary negative log-likelihood."""

    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)

    eps = 1e-12
    p = np.clip(p, eps, 1 - eps)

    return float(
        -np.mean(
            y * np.log(p)
            + (1 - y) * np.log(1 - p)
        )
    )


# ------------------------------------------------------------
# Calibration methods
# ------------------------------------------------------------

def fit_temperature(l0_tr, l1_tr, y_tr):
    """Find the temperature minimizing negative log-likelihood."""

    logT_grid = np.linspace(
        LOGT_MIN, LOGT_MAX, LOGT_STEPS
    )

    best_T = None
    best_nll = np.inf

    for logT in logT_grid:

        T = float(np.exp(logT))
        p = p_temperature_from_logits(
            l0_tr, l1_tr, T
        )

        val = nll_from_p(y_tr, p)

        if val < best_nll:
            best_nll = val
            best_T = T

    return float(best_T)


def fit_platt(z_tr, y_tr):
    """Fit logistic calibration using logit differences."""

    X = z_tr.reshape(-1, 1)

    lr = LogisticRegression(solver="lbfgs")
    lr.fit(X, y_tr)

    a = float(lr.coef_.ravel()[0])
    b = float(lr.intercept_.ravel()[0])

    return a, b


def apply_platt(z, a, b):
    return sigmoid(a * z + b)


def fit_isotonic(z_tr, y_tr):
    """Fit isotonic probability calibration."""

    iso = IsotonicRegression(out_of_bounds="clip")
    iso.fit(z_tr, y_tr)

    return iso


def kde_curve(vals, grid):
    """Estimate the probability density of predicted scores."""

    vals = np.asarray(vals, dtype=float)

    if len(vals) < 2:
        return np.zeros_like(grid)

    kde = gaussian_kde(vals)
    return kde(grid)


# ------------------------------------------------------------
# Main workflow
# ------------------------------------------------------------

def main():

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Load test-set logits
    df = pd.read_excel(IN_FILE)

    y = df["y_true"].astype(int).to_numpy()
    l0 = df["logit0"].astype(float).to_numpy()
    l1 = df["logit1"].astype(float).to_numpy()

    z = z_from_logits(l0, l1)

    # Stratified cross-validation
    skf = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    # Store out-of-fold probabilities
    p_oof = {
        "uncal": np.full_like(z, np.nan, dtype=float),
        "temp": np.full_like(z, np.nan, dtype=float),
        "platt": np.full_like(z, np.nan, dtype=float),
        "iso": np.full_like(z, np.nan, dtype=float),
    }

    # --------------------------------------------------------
    # Cross-validation
    # --------------------------------------------------------

    for fold, (tr, te) in enumerate(
        skf.split(z, y), start=1
    ):

        print(f"Calibration fold {fold}/{N_SPLITS}")

        y_tr = y[tr]
        z_tr, z_te = z[tr], z[te]

        l0_tr, l1_tr = l0[tr], l1[tr]
        l0_te, l1_te = l0[te], l1[te]

        # Uncalibrated
        p_oof["uncal"][te] = sigmoid(z_te)

        # Temperature scaling
        T = fit_temperature(l0_tr, l1_tr, y_tr)

        p_oof["temp"][te] = p_temperature_from_logits(
            l0_te, l1_te, T
        )

        # Platt scaling
        a, b = fit_platt(z_tr, y_tr)

        p_oof["platt"][te] = apply_platt(
            z_te, a, b
        )

        # Isotonic regression
        iso = fit_isotonic(z_tr, y_tr)
        p_oof["iso"][te] = iso.predict(z_te)

    # Verify calculated probabilities
    for key in p_oof:
        assert np.isfinite(p_oof[key]).all(), (
            f"NaNs in {key}"
        )

    # --------------------------------------------------------
    # Classification metrics
    # --------------------------------------------------------

    print("\n=== METRICS (OOF) ===")

    for key in ["uncal", "temp", "platt", "iso"]:

        p = p_oof[key]

        auc = roc_auc_score(y, p)
        pred_05 = (p >= 0.5).astype(int)

        acc = accuracy_score(y, pred_05)
        f1 = f1_score(y, pred_05)
        cm = confusion_matrix(
            y, pred_05, labels=[0, 1]
        )

        print(f"\nMethod: {key}")
        print(f"AUC: {auc:.4f}")
        print(f"Accuracy @0.5: {acc:.4f}")
        print(f"F1 @0.5: {f1:.4f}")
        print("Confusion matrix:")
        print(cm)

    methods = [
        ("uncal", "Uncalibrated"),
        ("temp", "Temperature"),
        ("platt", "Platt"),
        ("iso", "Isotonic"),
    ]

    # --------------------------------------------------------
    # Plot predicted probability vs. true class
    # --------------------------------------------------------

    fig, axes = plt.subplots(
        2, 2,
        figsize=(10, 8),
        sharex=True,
        sharey=True,
    )

    axes = axes.ravel()

    rng = np.random.default_rng(0)
    jitter = (rng.random(len(y)) - 0.5) * 0.12

    for ax, (key, title) in zip(axes, methods):

        yy = y + jitter

        ax.scatter(
            p_oof[key],
            yy,
            s=18,
            alpha=0.6,
        )

        ax.set_title(title)
        ax.set_xlim(0, 1)
        ax.set_ylim(-0.2, 1.2)
        ax.set_yticks([0, 1])
        ax.set_yticklabels(["Co (0)", "WC (1)"])
        ax.grid(True, alpha=0.2)

    fig.supxlabel("Predicted probability p(WC)")
    fig.supylabel("True label")

    plt.tight_layout()

    out_scatter = OUT_DIR / "scatter_p_vs_true_CV_OOF.png"

    fig.savefig(
        out_scatter,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    # --------------------------------------------------------
    # Plot probability densities by class
    # --------------------------------------------------------

    grid = np.linspace(0, 1, 400)

    fig, axes = plt.subplots(
        2, 2,
        figsize=(10, 8),
        sharex=True,
        sharey=True,
    )

    axes = axes.ravel()

    for ax, (key, title) in zip(axes, methods):

        p = p_oof[key]

        p1 = p[y == 1]
        p0 = p[y == 0]

        d1 = kde_curve(p1, grid)
        d0 = kde_curve(p0, grid)

        ax.plot(
            grid, d1,
            label="WC true (y=1)"
        )
        ax.plot(
            grid, d0,
            label="Co true (y=0)"
        )

        ax.set_title(title)
        ax.set_xlim(0, 1)
        ax.grid(True, alpha=0.2)

    axes[0].legend(loc="best")

    fig.supxlabel("Predicted probability p(WC)")
    fig.supylabel("Density (KDE)")

    plt.tight_layout()

    out_kde = OUT_DIR / "kde_p_by_class_CV_OOF.png"

    fig.savefig(
        out_kde,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    # --------------------------------------------------------
    # Save out-of-fold probabilities
    # --------------------------------------------------------

    out_xlsx = OUT_DIR / "oof_probabilities_all_methods.xlsx"

    out_df = pd.DataFrame({
        "y_true": y,
        "logit0": l0,
        "logit1": l1,
        "z": z,
        "p_uncal_oof": p_oof["uncal"],
        "p_temp_oof": p_oof["temp"],
        "p_platt_oof": p_oof["platt"],
        "p_iso_oof": p_oof["iso"],
    })

    out_df.to_excel(out_xlsx, index=False)

    print(f"Saved: {out_scatter}")
    print(f"Saved: {out_kde}")
    print(f"Saved: {out_xlsx}")


if __name__ == "__main__":
    main()
