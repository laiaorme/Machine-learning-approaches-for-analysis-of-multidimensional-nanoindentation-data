
"""Fit score calibrators on labeled CNN logits and apply them to Map E.

Important: the labeled logits currently come from the held-out test split.
This is post-hoc calibration, not an independent test-set evaluation.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression


# ------------------------------------------------------------
# Paths
# ------------------------------------------------------------

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent.parent

CAL_FILE = (
    PROJECT_ROOT / "Outputs" / "CNN" / "test_set_results"
    / "testsplit_outputs_logits_probs.xlsx"
)

MAPE_FILE = (
    PROJECT_ROOT / "Outputs" / "CNN" / "map_E_predictions"
    / "Results_mapE_MC_logits.xlsx"
)

OUT_FILE = (
    PROJECT_ROOT / "Outputs" / "CNN" / "map_E_predictions"
    / "Results_mapE_MC_logits_with_calibration.xlsx"
)


# ------------------------------------------------------------
# Temperature scaling configuration
# ------------------------------------------------------------

LOGT_MIN = np.log(0.05)
LOGT_MAX = np.log(50.0)
LOGT_STEPS = 400


# ------------------------------------------------------------
# Calibration functions
# ------------------------------------------------------------

def sigmoid(x):
    x = np.asarray(x, dtype=float)
    x = np.clip(x, -50, 50)
    return 1.0 / (1.0 + np.exp(-x))


def z_from_logits(logit0, logit1):
    return (
        np.asarray(logit1, dtype=float)
        - np.asarray(logit0, dtype=float)
    )


def nll_from_p(y, p):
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


def fit_temperature(z_tr, y_tr):
    logT_grid = np.linspace(
        LOGT_MIN, LOGT_MAX, LOGT_STEPS
    )

    best_T, best_nll = None, np.inf

    for logT in logT_grid:
        T = float(np.exp(logT))
        val = nll_from_p(
            y_tr, sigmoid(z_tr / T)
        )

        if val < best_nll:
            best_T, best_nll = T, val

    return float(best_T), float(best_nll)


def fit_platt(z_tr, y_tr):
    lr = LogisticRegression(solver="lbfgs")

    lr.fit(z_tr.reshape(-1, 1), y_tr)

    a = float(lr.coef_.ravel()[0])
    b = float(lr.intercept_.ravel()[0])

    return a, b


def apply_platt(z, a, b):
    return sigmoid(a * z + b)


def fit_isotonic(z_tr, y_tr):
    iso = IsotonicRegression(
        out_of_bounds="clip"
    )

    iso.fit(z_tr, y_tr)

    return iso


# ------------------------------------------------------------
# Main
# ------------------------------------------------------------

def main():
    if not CAL_FILE.is_file():
        raise FileNotFoundError(
            f"Labeled CNN logits not found: {CAL_FILE}"
        )

    if not MAPE_FILE.is_file():
        raise FileNotFoundError(
            f"Map-E predictions not found: {MAPE_FILE}"
        )

    # --------------------------------------------------------
    # 1. Fit calibrators on labeled data
    # --------------------------------------------------------

    df_cal = pd.read_excel(CAL_FILE)

    y = df_cal["y_true"].astype(int).to_numpy()

    if {"logit0", "logit1"}.issubset(df_cal.columns):
        z_cal = z_from_logits(
            df_cal["logit0"],
            df_cal["logit1"],
        )

    elif "logit_diff_mean" in df_cal.columns:
        z_cal = (
            df_cal["logit_diff_mean"]
            .astype(float)
            .to_numpy()
        )

    elif "z" in df_cal.columns:
        z_cal = (
            df_cal["z"]
            .astype(float)
            .to_numpy()
        )

    else:
        raise ValueError(
            "Calibration data requires logits or a logit difference."
        )

    if not np.isfinite(z_cal).all() or not np.isin(y, [0, 1]).all():
        raise ValueError(
            "Invalid calibration labels or logits."
        )

    if np.unique(y).size != 2:
        raise ValueError(
            "Calibration requires both classes (0 and 1)."
        )

    temperature, nll = fit_temperature(z_cal, y)
    a, b = fit_platt(z_cal, y)
    iso = fit_isotonic(z_cal, y)

    print(f"Calibration data: {CAL_FILE}")
    print(f"Temperature: {temperature:.6f}, NLL: {nll:.6f}")
    print(f"Platt: a={a:.6f}, b={b:.6f}")

    # --------------------------------------------------------
    # 2. Load Map-E predictions
    # --------------------------------------------------------

    df_map = pd.read_excel(MAPE_FILE)

    required = {
        "logit_diff_mean",
        "Class_0_mean",
        "Class_1_mean",
    }

    missing = required - set(df_map.columns)

    if missing:
        raise ValueError(
            f"Map-E results missing required columns: {sorted(missing)}"
        )

    # Invalid tests have zero class probabilities and z=0.
    # Valid MC predictions have probabilities summing to ~1.
    probability_sum = (
        pd.to_numeric(
            df_map["Class_0_mean"], errors="coerce"
        )
        + pd.to_numeric(
            df_map["Class_1_mean"], errors="coerce"
        )
    )

    z_all = pd.to_numeric(
        df_map["logit_diff_mean"],
        errors="coerce",
    )

    valid = (
        probability_sum.between(0.999, 1.001)
        & np.isfinite(z_all)
    )

    z_map = z_all.loc[valid].to_numpy(dtype=float)

    # --------------------------------------------------------
    # 3. Apply calibrations
    # --------------------------------------------------------

    p_uncal = sigmoid(z_map)
    p_temp = sigmoid(z_map / temperature)
    p_platt = apply_platt(z_map, a, b)

    p_iso = (
        iso.predict(z_map)
        if len(z_map)
        else np.array([], dtype=float)
    )

    outputs = {
        "p_wc_uncal_from_zmean": p_uncal,
        "p_wc_temp_from_zmean": p_temp,
        "p_wc_platt_from_zmean": p_platt,
        "p_wc_iso_from_zmean": p_iso,

        "conf_uncal": np.maximum(
            p_uncal, 1 - p_uncal
        ),
        "conf_temp": np.maximum(
            p_temp, 1 - p_temp
        ),
        "conf_platt": np.maximum(
            p_platt, 1 - p_platt
        ),
        "conf_iso": np.maximum(
            p_iso, 1 - p_iso
        ),
    }

    for name, values in outputs.items():
        df_map[name] = np.nan
        df_map.loc[valid, name] = values

    # --------------------------------------------------------
    # 4. Save results
    # --------------------------------------------------------

    OUT_FILE.parent.mkdir(
        parents=True, exist_ok=True
    )

    df_map.to_excel(
        OUT_FILE,
        index=False,
    )

    print(
        f"Calibrated {valid.sum()} valid tests; "
        f"{len(df_map) - valid.sum()} without a valid MC result."
    )

    print(f"Saved: {OUT_FILE}")


if __name__ == "__main__":
    main()
