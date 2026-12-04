"""Shared helpers for the scripts in Validation/01_test_and_mapE_metrics.

Paths are resolved from the repository root. Provides the map E per-indent table
(registered SEM phase and the scores of every method), the clear-phase mask, a
paired DeLong test with midranks, a percentile bootstrap and a JSON writer.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata

ROOT = Path(__file__).resolve().parents[2]
UNIT = "01_test_and_mapE_metrics"
OUT_DIR = ROOT / "Outputs" / "Validation" / UNIT
REGISTRATION_CSV = ROOT / "Data" / "Map-E_per_indent_SEM_registration.csv"


def load_map_e():
    """Map E table, 624 indents: H_GPa, E_GPa, method scores, wc_fraction, sem_phase_WC."""
    return pd.read_csv(REGISTRATION_CSV).sort_values("test").reset_index(drop=True)


def clear_mask(wc_fraction):
    """Clear-phase indents: surface WC area fraction below 0.2 or above 0.8."""
    wc = np.asarray(wc_fraction, dtype=float)
    return (wc < 0.2) | (wc > 0.8)


def delong(y, score_a, score_b=None):
    """Fast DeLong (Sun and Xu, 2014) with midranks.

    One score: returns (AUC, standard error).
    Two scores on the same indents: returns (AUC_a, AUC_b, AUC_a - AUC_b, z, two-sided P).
    """
    y = np.asarray(y).astype(bool)
    scores = [np.asarray(score_a, float)] + ([] if score_b is None else [np.asarray(score_b, float)])
    m, n = int(y.sum()), int((~y).sum())
    auc, v10, v01 = [], [], []
    for s in scores:
        tx, ty, tz = rankdata(s[y]), rankdata(s[~y]), rankdata(s)
        auc.append((tz[y].sum() - m * (m + 1) / 2) / (m * n))
        v10.append((tz[y] - tx) / n)
        v01.append(1 - (tz[~y] - ty) / m)
    cov = np.atleast_2d(np.cov(np.array(v10)) / m + np.cov(np.array(v01)) / n)
    if score_b is None:
        return float(auc[0]), float(np.sqrt(cov[0, 0]))
    d = auc[0] - auc[1]
    z = d / np.sqrt(cov[0, 0] + cov[1, 1] - 2 * cov[0, 1])
    return float(auc[0]), float(auc[1]), float(d), float(z), float(2 * norm.sf(abs(z)))


def bootstrap(fun, n, n_boot=5000, seed=0):
    """Resample n indices with replacement n_boot times (numpy default_rng(seed)).

    fun(idx) returns a value or a list of values, or None to skip a resample that
    holds a single class. Returns an array with one row per kept resample.
    """
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        v = fun(idx)
        if v is not None:
            out.append(v)
    return np.array(out)


def ci95(values):
    """95% percentile interval."""
    return [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))]


def raw_hardness_window(file_path, depth_min_nm=20.0, depth_max_nm=100.0):
    """Unsmoothed CSM hardness (GPa) against contact depth (nm) of one FemtoTools TXT file.

    Reads and filters the file as Pipelines/RF/functions.py process_test_file does (rows with
    valid hardness, contact depth and stiffness; contact depth within the window; hardness
    above 1 MPa; sorted by contact depth), without smoothing or normalisation.
    """
    with open(file_path, "r", encoding="latin1", errors="ignore") as f:
        hdr = next(i for i, line in enumerate(f) if line.strip().startswith("Index"))
    df = pd.read_csv(file_path, sep="\t", header=hdr, skiprows=[hdr + 1], encoding="latin1", engine="python")
    df.columns = df.columns.astype(str).str.strip()
    for c in ("Contact Depth", "Hardness", "Stiffness"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df[~df["Hardness"].isna()].dropna(subset=["Contact Depth", "Stiffness"])
    depth = df["Contact Depth"].to_numpy(float) * 1000.0
    hard = df["Hardness"].to_numpy(float)
    m = (depth >= depth_min_nm) & (depth <= depth_max_nm) & (hard > 1.0)
    order = np.argsort(depth[m])
    return depth[m][order], hard[m][order] / 1000.0


def write_json(name, obj):
    """Write obj to Outputs/Validation/<unit>/<name> and return the path."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / name
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, default=lambda x: x.item() if hasattr(x, "item") else list(x))
    return path
