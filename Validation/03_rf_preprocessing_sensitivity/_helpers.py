"""Shared helpers for the preprocessing-sensitivity analyses of the PCA-Random Forest.

The curve reading, depth window, hardness threshold, sorting, smoothing (rolling median
followed by a second-order Savitzky-Golay filter with an odd window of about 10% of the
points), min-max normalisation and equispaced resampling are those of
Pipelines/RF/functions.py. The smoothing is re-stated here as a separate function because
the sensitivity analyses need the raw, the smoothed and the normalised curves separately;
00_check_preprocessing.py verifies that the two implementations give identical inputs.

Environment: exact RF stack (Python 3.12, scikit-learn 1.5.0, NumPy 1.26.4, pandas 2.2.2,
SciPy 1.13.1).
"""
import glob
import json
import re
import sys
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "Data"
RF_OUT = ROOT / "Outputs" / "RF"
OUT = ROOT / "Outputs" / "Validation" / "03_rf_preprocessing_sensitivity"
sys.path.insert(0, str(ROOT / "Pipelines" / "RF"))
import functions as F  # noqa: E402  (preprocessing of the PCA-Random Forest pipeline)

COLUMNS = ["Phase", "Time", "Pos Y", "Pos Z", "Stiffness", "Contact Depth", "Hardness"]
COL = {c: i for i, c in enumerate(COLUMNS)}
DEPTH_MIN_NM, DEPTH_MAX_NM = 20.0, 100.0
MAPS = "ABCDE"


# ----------------------------------------------------------------------------- reading
@lru_cache(maxsize=None)
def _files(m):
    """Map index -> file path for one map (file *_N.txt holds test N, 0-based)."""
    out = {}
    for p in glob.glob(str(DATA / f"Map-{m}" / "*.txt")):
        out[int(re.search(r"_(\d+)\.txt$", p).group(1))] = p
    return out


@lru_cache(maxsize=None)
def raw(m, t):
    """Raw FemtoTools columns of test t of map m (header row 'Index', units row skipped)."""
    p = _files(m)[t]
    with open(p, encoding="latin1", errors="ignore") as f:
        lines = f.readlines()
    hdr = next(i for i, line in enumerate(lines) if line.strip().startswith("Index"))
    names = [c.strip() for c in lines[hdr].rstrip("\n").split("\t")]
    df = pd.read_csv(p, sep="\t", skiprows=hdr + 2, header=None, names=names,
                     encoding="latin1", usecols=COLUMNS)
    return df[COLUMNS].apply(pd.to_numeric, errors="coerce").to_numpy(float)


def curve(m, t, lo=DEPTH_MIN_NM, hi=DEPTH_MAX_NM):
    """Contact depth (nm), hardness (GPa) and contact stiffness (N/m) of one indent:
    finite rows, lo <= depth <= hi, hardness > 1 MPa, sorted by contact depth."""
    a = raw(m, t)
    hc, H, S = a[:, COL["Contact Depth"]] * 1000.0, a[:, COL["Hardness"]], a[:, COL["Stiffness"]]
    ok = np.isfinite(hc) & np.isfinite(H) & np.isfinite(S)
    hc, H, S = hc[ok], H[ok], S[ok]
    k = (hc >= lo) & (hc <= hi) & (H > 1.0)
    hc, H, S = hc[k], H[k], S[k]
    o = np.argsort(hc)
    return hc[o], H[o] / 1000.0, S[o]


def pos_z(m, t):
    """Stage position Z (um) at the first loading sample; it increases from one grid row to the next."""
    a = raw(m, t)
    ld = a[:, COL["Phase"]] == 2
    return a[ld, COL["Pos Z"]][0] if ld.any() else np.nan


def grid(t):
    """(row, column) of test t on the 25 x 25 grid; the scan is boustrophedon (serpentine)."""
    r = t // 25
    return r, (t % 25 if r % 2 == 0 else 24 - t % 25)


# ----------------------------------------------------------------------- preprocessing
def smooth(v):
    """Rolling median followed by a Savitzky-Golay filter (order 2), as in functions.process_test_file."""
    n = len(v)
    win = int(max(5, n * 0.1))
    if win % 2 == 0:
        win += 1
    if win >= n:
        win = n - 1 if (n - 1) % 2 == 1 else n - 2
    if win < 3:
        win = 3
    s = pd.Series(v).rolling(win, center=True, min_periods=win // 2).median()
    return savgol_filter(s.bfill().ffill().to_numpy(dtype=float), win, 2, mode="interp")


minmax = F._minmax_01
ds = F.downsample_equispaced


def processed(m, t, lo=DEPTH_MIN_NM, hi=DEPTH_MAX_NM, normalise=True):
    """(stiffness, hardness) smoothed and, by default, min-max normalised; None if < 5 points."""
    hc, H, S = curve(m, t, lo, hi)
    if len(hc) < 5:
        return None
    s, h = smooth(S), smooth(H)
    return (minmax(s), minmax(h)) if normalise else (s, h)


# ------------------------------------------------------------------- labelled set, model
def labels():
    """Labelled curves with map letter and test number."""
    names, y = F.load_labels(DATA / "training_labels.xlsx")
    lab = pd.DataFrame({"test_name": [str(n).strip() for n in names], "label": y})
    lab["map"] = lab.test_name.str.extract(r"Map-(\w)_")[0]
    lab["t"] = lab.test_name.str.extract(r"Test\s*(\d+)")[0].astype(int)
    return lab


def build(normalise=True):
    """Feature matrices of the labelled set (curves resampled to the shortest length L)."""
    lab = labels()
    St, Hd, keep = [], [], []
    for i, r in lab.iterrows():
        res = processed(r["map"], r.t, normalise=normalise)
        if res is None:
            continue
        St.append(res[0]); Hd.append(res[1]); keep.append(i)
    L = min(len(s) for s in St)
    XS = np.vstack([ds(s, L) for s in St]); XH = np.vstack([ds(h, L) for h in Hd])
    return XS, XH, lab.loc[keep].reset_index(drop=True), L


def split(lab):
    """Class-balanced 80/20 partition of functions.balanced_train_test_split (seed 42)."""
    y = lab.label.tolist()
    tr, _, _, te, _, _ = F.balanced_train_test_split(list(range(len(y))), y, lab.test_name.tolist(), 0.2)
    return np.array(tr), np.array(te)


def fit(XS, XH, y, seed=42, n_components=10):
    """Two PCAs (10 components each) and a Random Forest of 300 trees, as in
    functions.train_separate_pcas_and_rf."""
    ps = PCA(n_components=n_components, random_state=42)
    ph = PCA(n_components=n_components, random_state=42)
    Z = np.hstack([ps.fit_transform(XS), ph.fit_transform(XH)])
    clf = RandomForestClassifier(n_estimators=300, max_features="sqrt", random_state=seed, n_jobs=-1)
    return clf.fit(Z, y), ps, ph


def stored_model():
    """Trained forest and PCAs deposited in Outputs/RF/trained_models."""
    d = RF_OUT / "trained_models"
    return (joblib.load(d / "random_forest_model.pkl"), joblib.load(d / "pca_stiff.pkl"),
            joblib.load(d / "pca_hard.pkl"))


def proba(model, XS, XH):
    """WC probability (class 1)."""
    clf, ps, ph = model
    p = clf.predict_proba(np.hstack([ps.transform(XS), ph.transform(XH)]))
    return p[:, list(clf.classes_).index(1)]


def map_matrix(m, L, normalise=True, tests=None):
    """Feature matrices of all valid indents of one map."""
    XS, XH, T = [], [], []
    for t in (range(625) if tests is None else tests):
        r = processed(m, t, normalise=normalise)
        if r is None:
            continue
        XS.append(ds(r[0], L)); XH.append(ds(r[1], L)); T.append(t)
    return np.vstack(XS), np.vstack(XH), np.array(T)


def map_e_table():
    """Per-indent table of the evaluation map registered to the SEM micrograph (624 indents)."""
    return pd.read_csv(DATA / "Map-E_per_indent_SEM_registration.csv")


# ----------------------------------------------------------------------------- output
def save(name, obj):
    """Write a JSON result to Outputs/Validation/03_rf_preprocessing_sensitivity and print it."""
    OUT.mkdir(parents=True, exist_ok=True)
    conv = lambda x: x.item() if hasattr(x, "item") else list(x)  # noqa: E731
    with open(OUT / f"{name}.json", "w") as f:
        json.dump(obj, f, indent=1, default=conv)
    print(json.dumps(obj, indent=1, default=conv))



# ------------------------------------------------- blocked cross-validation on map E
def row_bands_map_e(tests, n_bands=5):
    """Contiguous row bands of map E: rank of the stage position Z cut into equal-count row bands, no guard row."""
    z = pd.Series([pos_z("E", t) for t in tests])
    return pd.qcut(z.rank(method="first"), n_bands, labels=False).values


def blocked_cv_auc(feats, y, bands, seed=42, pca=True):
    """ROC-AUC of out-of-fold WC probabilities under GroupKFold over the row bands.
    Each matrix in feats is reduced by its own 10-component PCA (fitted on the training folds),
    the scores are concatenated and classified by a 300-tree Random Forest."""
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold
    p = np.zeros(len(y))
    for a, b in GroupKFold(len(np.unique(bands))).split(feats[0], y, bands):
        if pca:
            pcs = [PCA(10, random_state=42).fit(X[a]) for X in feats]
            Za = np.hstack([pc.transform(X[a]) for pc, X in zip(pcs, feats)])
            Zb = np.hstack([pc.transform(X[b]) for pc, X in zip(pcs, feats)])
        else:
            Za, Zb = np.hstack([X[a] for X in feats]), np.hstack([X[b] for X in feats])
        clf = RandomForestClassifier(300, max_features="sqrt", random_state=seed, n_jobs=-1)
        p[b] = clf.fit(Za, y[a]).predict_proba(Zb)[:, 1]
    return float(roc_auc_score(y, p))
