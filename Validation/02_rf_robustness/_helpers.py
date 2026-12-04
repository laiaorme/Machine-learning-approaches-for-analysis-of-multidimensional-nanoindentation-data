"""Shared helpers for the PCA-Random Forest robustness analyses (Validation/02_rf_robustness).

Reads the raw FemtoTools CSM curves of maps A-E (Data/Map-X/*_N.txt, N = test number, 0-based),
the training labels (Data/training_labels.xlsx) and the registered SEM phase of map E
(Data/Map-E_per_indent_SEM_registration.csv), and applies the preprocessing of the feature-based
route: contact depth window (default 20 to 100 nm), hardness > 1 MPa, sort by contact depth,
rolling median followed by a second-order Savitzky-Golay filter (odd window of about 10% of the
points), min-max normalisation to [0, 1] and equispaced resampling to the length of the shortest
labelled curve (169 points for 20 to 100 nm). Normalisation and resampling are imported from
Pipelines/RF/functions.py; the smoothing is the same as in process_test_file of that module,
applied here to arrays read once per file so that the depth window, the normalisation and the
input quantities can be varied.

Environment: exact RF stack (Python 3.12, scikit-learn 1.5.0, NumPy 1.26.4, pandas 2.2, SciPy 1.13).
"""
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.signal import savgol_filter
from scipy.stats import norm
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "Data"
OUT_RF = ROOT / "Outputs" / "RF"
OUT = ROOT / "Outputs" / "Validation" / "02_rf_robustness"
sys.path.insert(0, str(ROOT / "Pipelines" / "RF"))
import functions as F  # noqa: E402  (preprocessing of the feature-based route)

COLS = ["Contact Depth", "Hardness", "Stiffness", "Real Force"]
C = {k: i for i, k in enumerate(COLS)}
SEED = 42
_RAW = {}


# ---------------------------------------------------------------- raw data
def _read(path):
    """Columns of COLS (contact depth um, hardness MPa, stiffness N/m, force uN) as float64."""
    with open(path, encoding="latin1", errors="ignore") as f:
        lines = f.readlines()
    hdr = next(i for i, L in enumerate(lines) if L.strip().startswith("Index"))
    names = [c.strip() for c in lines[hdr].rstrip("\n").split("\t")]
    df = pd.read_csv(path, sep="\t", skiprows=hdr + 2, header=None, names=names, encoding="latin1", usecols=COLS)
    return df[COLS].apply(pd.to_numeric, errors="coerce").to_numpy(float)


def _files(m):
    return {int(re.search(r"_(\d+)\.txt$", p.name).group(1)): p for p in (DATA / f"Map-{m}").glob("*.txt")}


def load_raw(keys):
    """Parse the raw files of the given keys ('A_12', 'E_0', ...) once, in parallel."""
    need = [k for k in keys if k not in _RAW]
    files = {m: _files(m) for m in sorted({k.split("_")[0] for k in need})}
    arr = Parallel(n_jobs=-1, batch_size=16)(delayed(_read)(files[k.split("_")[0]][int(k.split("_")[1])]) for k in need)
    _RAW.update(zip(need, arr))


def raw(key):
    if key not in _RAW:
        load_raw([key])
    return _RAW[key]


# ---------------------------------------------------------------- preprocessing
def curve(key, lo=20.0, hi=100.0):
    """Contact depth (nm), hardness (GPa), stiffness (N/m): finite rows, depth window, H > 1 MPa, sorted by depth."""
    a = raw(key)
    hc, H, S = a[:, C["Contact Depth"]] * 1000.0, a[:, C["Hardness"]], a[:, C["Stiffness"]]
    ok = np.isfinite(hc) & np.isfinite(H) & np.isfinite(S)
    hc, H, S = hc[ok], H[ok], S[ok]
    m = (hc >= lo) & (hc <= hi) & (H > 1.0)
    hc, H, S = hc[m], H[m], S[m]
    o = np.argsort(hc)
    return hc[o], H[o] / 1000.0, S[o]


def smooth(v):
    """Rolling median and second-order Savitzky-Golay filter, window as in functions.process_test_file."""
    n = len(v)
    win = int(max(5, n * 0.1))
    if win % 2 == 0:
        win += 1
    if win >= n:
        win = n - 1 if (n - 1) % 2 == 1 else n - 2
    if win < 3:
        win = 3
    s = pd.Series(v).rolling(win, center=True, min_periods=win // 2).median().bfill().ffill().to_numpy(dtype=float)
    return savgol_filter(s, win, 2, mode="interp")


def proc(key, lo=20.0, hi=100.0, normalise=True):
    """(stiffness, hardness) smoothed and, by default, min-max normalised; None if fewer than 5 points."""
    hc, H, S = curve(key, lo, hi)
    if len(hc) < 5:
        return None
    s, h = smooth(S), smooth(H)
    return (F._minmax_01(s), F._minmax_01(h)) if normalise else (s, h)


def ds(x, n, dtype=np.float32):
    """Equispaced resampling to n points (functions.downsample_equispaced), cast to dtype."""
    return F.downsample_equispaced(np.asarray(x, float), n).astype(dtype)


# ---------------------------------------------------------------- labelled set and evaluation map
def labels():
    lab = pd.read_excel(DATA / "training_labels.xlsx", sheet_name="Sheet1")
    lab["test_name"] = lab.test_name.astype(str).str.strip()
    lab["map"] = lab.test_name.str.extract(r"Map-(\w)_")[0]
    lab["t"] = lab.test_name.str.extract(r"Test\s*(\d+)")[0].astype(int)
    lab["key"] = lab["map"] + "_" + lab.t.astype(str)
    return lab


def map_e():
    """Per-indent table of map E (624 indents registered to the SEM micrograph), indexed by test number."""
    return pd.read_csv(DATA / "Map-E_per_indent_SEM_registration.csv").set_index("test")


def preload():
    lab = labels()
    load_raw(list(lab.key) + [f"E_{t}" for t in range(625)])


def build(lo=20.0, hi=100.0, normalise=True, L=None, dtype=np.float32):
    """Stiffness and hardness matrices of the labelled curves; curves with fewer than 5 points are dropped."""
    lab = labels()
    St, Hd, keep = [], [], []
    for i, r in lab.iterrows():
        res = proc(r.key, lo, hi, normalise)
        if res is None:
            continue
        St.append(res[0]); Hd.append(res[1]); keep.append(i)
    if L is None:
        L = min(len(s) for s in St)
    XS = np.vstack([ds(s, L, dtype) for s in St])
    XH = np.vstack([ds(h, L, dtype) for h in Hd])
    return XS, XH, lab.loc[keep].reset_index(drop=True), L


def map_matrix(m, L, lo=20.0, hi=100.0, normalise=True, tests=None, dtype=np.float32):
    XS, XH, T = [], [], []
    for t in (range(625) if tests is None else tests):
        r = proc(f"{m}_{t}", lo, hi, normalise)
        if r is None:
            continue
        XS.append(ds(r[0], L, dtype)); XH.append(ds(r[1], L, dtype)); T.append(t)
    return np.vstack(XS), np.vstack(XH), np.array(T)


def split(y):
    """80/20 split drawn separately within each class (seed 42), as in functions.balanced_train_test_split."""
    i0 = np.where(y == 0)[0].tolist(); i1 = np.where(y == 1)[0].tolist()
    a0, b0 = train_test_split(i0, test_size=0.2, random_state=SEED)
    a1, b1 = train_test_split(i1, test_size=0.2, random_state=SEED)
    return np.array(a0 + a1), np.array(b0 + b1)


# ---------------------------------------------------------------- model
def rf(seed=SEED):
    return RandomForestClassifier(n_estimators=300, max_features="sqrt", random_state=seed, n_jobs=-1)


def fit(XS, XH, y, nc=10, seed=SEED):
    """Two PCAs (stiffness, hardness; 10 components each) and a 300-tree forest on [PC_S, PC_H]."""
    ps = PCA(n_components=nc, random_state=SEED); ph = PCA(n_components=nc, random_state=SEED)
    Z = np.hstack([ps.fit_transform(XS), ph.fit_transform(XH)])
    return rf(seed).fit(Z, y), ps, ph


def features(model, XS, XH):
    clf, ps, ph = model
    return np.hstack([ps.transform(XS), ph.transform(XH)])


def proba(model, XS, XH):
    clf = model[0]
    return clf.predict_proba(features(model, XS, XH))[:, list(clf.classes_).index(1)]


# ---------------------------------------------------------------- statistics
def _midrank(x):
    o = np.argsort(x); s = x[o]; n = len(x); r = np.zeros(n); i = 0
    while i < n:
        j = i
        while j < n and s[j] == s[i]:
            j += 1
        r[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    out = np.empty(n); out[o] = r
    return out


def delong(y, a, b):
    """Paired DeLong test (fast algorithm of Sun and Xu, midranks): AUC_a, AUC_b, AUC_a - AUC_b, z, two-sided P."""
    y = np.asarray(y).astype(bool); preds = [np.asarray(a, float), np.asarray(b, float)]
    m, n = y.sum(), (~y).sum(); V10, V01, A = [], [], []
    for p in preds:
        tx, ty, tz = _midrank(p[y]), _midrank(p[~y]), _midrank(p)
        A.append((tz[y].sum() - m * (m + 1) / 2) / (m * n)); V10.append((tz[y] - tx) / n); V01.append(1 - (tz[~y] - ty) / m)
    S = np.cov(np.array(V10)) / m + np.cov(np.array(V01)) / n
    d = A[0] - A[1]; z = d / np.sqrt(S[0, 0] + S[1, 1] - 2 * S[0, 1])
    return dict(auc_a=float(A[0]), auc_b=float(A[1]), diff=float(d), z=float(z), P=float(2 * norm.sf(abs(z))))


def boot_auc_ci(y, p, B=2000, seed=0):
    """95% percentile interval of the ROC-AUC over B bootstrap resamples (resamples with one class skipped)."""
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(seed); v = []
    for _ in range(B):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max():
            v.append(roc_auc_score(y[i], p[i]))
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def save(name, obj):
    OUT.mkdir(parents=True, exist_ok=True)
    conv = lambda x: x.item() if hasattr(x, "item") else list(x)
    with open(OUT / f"{name}.json", "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, default=conv)
    print(json.dumps(obj, indent=1, default=conv))


def env():
    import sklearn
    return dict(sklearn=sklearn.__version__, numpy=np.__version__, pandas=pd.__version__)
