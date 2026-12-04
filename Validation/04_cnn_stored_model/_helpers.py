"""Shared helpers for the validation of the stored CNN (dual-branch GASF-ResNet34).

The curve reading, row filter, Savitzky-Golay smoothing, GASF encoding, viridis
rendering and ImageNet normalisation are imported from the public pipeline
(Pipelines/CNN/03_ResNet_testing/utils_ResNet_test.py) and the network definition
from Pipelines/CNN/02_ResNet_training_GAF/multiresnet34.py. The input window is
every point above 10 nm contact depth (0.01 um, no upper limit), the window on
which the stored weights were trained.

Environment: CNN stack (PyTorch 2.6.0 + CUDA 12.4, scikit-learn 1.9.1, pyts 0.14).
"""
import io
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from pyts.image import GramianAngularField
from scipy.optimize import minimize_scalar
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, train_test_split

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "Data"
LABELS = DATA / "training_labels.xlsx"
SEM_TABLE = DATA / "Map-E_per_indent_SEM_registration.csv"
CNN_OUT = ROOT / "Outputs" / "CNN"
WEIGHTS = CNN_OUT / "trained_models" / "Hardmetal-resnet34_custom-2curves.pth"
OUT = ROOT / "Outputs" / "Validation" / "04_cnn_stored_model"
CACHE = OUT / "cache"
OUT.mkdir(parents=True, exist_ok=True)
CACHE.mkdir(parents=True, exist_ok=True)

for sub in ("02_ResNet_training_GAF", "03_ResNet_testing"):
    p = str(ROOT / "Pipelines" / "CNN" / sub)
    if p not in sys.path:
        sys.path.insert(0, p)
from multiresnet34 import MultiResNet34  # noqa: E402
from utils_ResNet_test import DEFAULT_TRANSFORM, _series_to_gaf_rgb, _sg  # noqa: E402

LO, HI = 0.01, 10.0          # contact-depth window in um: every point above 10 nm
POLYORDER, MAX_WINDOW = 3, 51
MIN_LEN = 8
MAPS = ["Map-A", "Map-B", "Map-C", "Map-D", "Map-E"]


# ------------------------------------------------------------------ curves
def read_map(map_name):
    """{test id (str): DataFrame(Depth, Hardness, Stiffness, Force)} for one map, unfiltered."""
    out = {}
    for fp in sorted((DATA / map_name).glob("*.txt")):
        tid = fp.stem.rsplit("_", 1)[-1]
        d = pd.read_csv(fp, sep="\t", skiprows=[0, 1, 3], engine="c", encoding="latin1", low_memory=False)
        d = d.rename(columns={"Contact Depth": "Depth", "Force A": "Force"})
        for c in ("Depth", "Hardness", "Stiffness", "Force"):
            d[c] = pd.to_numeric(d[c], errors="coerce")
        assert tid not in out, f"more than one file for test {tid} of {map_name}"
        out[tid] = d[["Depth", "Hardness", "Stiffness", "Force"]]
    return out


def clean(d, use_force=False):
    """Row filter of the pipeline: H >= 1 and S >= 1 (inference); training images also Force A >= 1."""
    req = ["Depth", "Hardness", "Stiffness"] + (["Force"] if use_force else [])
    d = d.dropna(subset=req)
    d = d[(d.Hardness >= 1) & (d.Stiffness >= 1)]
    if use_force:
        d = d[d.Force >= 1]
    return d.reset_index(drop=True).sort_values("Depth")


def window(d, lo=LO, hi=HI):
    m = (d.Depth > lo) & (d.Depth < hi)
    return d.loc[m, "Hardness"].to_numpy(), d.loc[m, "Stiffness"].to_numpy()


def sg(v):
    return _sg(v, POLYORDER, MAX_WINDOW)


def gasf(series):
    arr = np.asarray(series, dtype=float)
    rng = arr.max() - arr.min()
    arr = np.zeros_like(arr) if rng == 0 else 2 * (arr - arr.min()) / rng - 1
    return GramianAngularField(method="summation").fit_transform(arr.reshape(1, -1))[0]


def tensor_direct(series):
    """Inference rendering: GASF mapped directly through viridis, resized to 224 x 224, ImageNet-normalised."""
    return _series_to_gaf_rgb(sg(series), "summation", DEFAULT_TRANSFORM)


def tensor_mpl(series):
    """Training-image rendering: GASF plotted with matplotlib (5 x 5 in figure, tight bbox) and saved as PNG."""
    fig = plt.figure(figsize=(5, 5))
    plt.imshow(gasf(sg(series)), cmap="viridis", origin="upper")
    plt.axis("off")
    buf = io.BytesIO()
    plt.savefig(buf, bbox_inches="tight", pad_inches=0, format="png")
    plt.close(fig)
    buf.seek(0)
    return DEFAULT_TRANSFORM(Image.open(buf).convert("RGB"))


RENDER = {"direct": tensor_direct, "mpl": tensor_mpl}


def curve_tensor(d, render="direct", lo=LO, hi=HI, h_transform=None):
    """(2, 3, 224, 224) input of one indent, or None if fewer than MIN_LEN points lie in the window."""
    d = clean(d, use_force=(render == "mpl"))
    h, s = window(d, lo, hi)
    if h.size < MIN_LEN:
        return None
    if h_transform is not None:
        hc = d.loc[(d.Depth > lo) & (d.Depth < hi), "Depth"].to_numpy()
        h = h_transform(h, hc)
    return torch.stack([RENDER[render](h), RENDER[render](s)])


# ------------------------------------------------------------------ labelled set and partition
def labelled_order():
    """The 1078 labelled curves in the dataset order of the training script (class 0 then 1, case-insensitive name order)
    and the train/test partition train_test_split(test_size=0.2, random_state=42)."""
    lab = pd.read_excel(LABELS)
    names, y = [], []
    for c in (0, 1):
        ns = sorted([f"{n}_{c}.png" for n, l in zip(lab.test_name, lab.label) if int(l) == c], key=str.upper)
        names += ns
        y += [c] * len(ns)
    names, y = np.array(names), np.array(y)
    tr, te = train_test_split(list(range(len(names))), test_size=0.2, random_state=42)
    return names, y, np.array(tr), np.array(te)


def split_name(png):
    """'Map-A_Test12_0.png' -> ('Map-A', '12')."""
    base = png.rsplit("_", 1)[0]
    m, t = base.split("_Test")
    return m, t


# ------------------------------------------------------------------ network
def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_model(dev):
    m = MultiResNet34(num_classes=2, num_curves=2, use_pretrained=False)
    m.load_state_dict(torch.load(WEIGHTS, map_location=dev, weights_only=True))
    return m.to(dev).eval()


@torch.no_grad()
def backbone_features(model, x):
    """Concatenated 1024-d backbone output (BatchNorm in eval mode, deterministic)."""
    return torch.cat([model.resnets[i](x[:, i]) for i in range(2)], dim=1)


def features(model, dev, items, batch=32):
    """Backbone features for an iterable of (2, 3, 224, 224) tensors (None entries skipped)."""
    Z, buf = [], []
    for x in items:
        if x is None:
            continue
        buf.append(x)
        if len(buf) == batch:
            Z.append(backbone_features(model, torch.stack(buf).to(dev)).cpu())
            buf = []
    if buf:
        Z.append(backbone_features(model, torch.stack(buf).to(dev)).cpu())
    return torch.cat(Z)


def fc_params(model):
    return model.fc.weight.detach().double().cpu(), model.fc.bias.detach().double().cpu()


def entropy(p, eps=1e-12):
    p = np.clip(p, eps, 1.0)
    return -(p * np.log(p)).sum(axis=-1)


def mc_dropout(z, w, b, T, seed, chunk=256):
    """T Monte Carlo dropout passes (p = 0.5) through the final layer on cached backbone features.
    Equivalent in distribution to running the full network with the dropout layer active, since the
    backbones are deterministic in eval mode. Entropies in nats. Returns per-indent arrays."""
    gen = torch.Generator().manual_seed(seed)
    z = z.double()
    n = z.shape[0]
    P = np.zeros((n, T, 2))
    for t in range(T):
        out = []
        for k in range(0, n, chunk):
            zz = z[k:k + chunk]
            mask = (torch.rand(zz.shape, generator=gen) >= 0.5).float() * 2.0
            out.append(torch.softmax((zz * mask) @ w.T + b, dim=1).double().numpy())
        P[:, t] = np.concatenate(out)
    mean = P.mean(axis=1)
    Hm, mH = entropy(mean), entropy(P).mean(axis=1)
    return dict(p1=mean[:, 1], std1=P[:, :, 1].std(axis=1), H_mean=Hm, mean_H=mH, MI=Hm - mH)


def eval_logit_diff(z, w, b):
    l = z.double() @ w.T + b
    return (l[:, 1] - l[:, 0]).numpy()


# ------------------------------------------------------------------ cached feature sets
def labelled_features(model, dev, render="direct"):
    """Features of the 1078 labelled curves in labelled_order(); cached."""
    f = CACHE / f"features_labelled_{render}.npz"
    names, y, tr, te = labelled_order()
    if f.exists():
        a = np.load(f)
        assert list(a["names"]) == list(names)
        return torch.from_numpy(a["z"]), names, y, tr, te
    raw = {m: read_map(m) for m in MAPS[:4]}
    items = []
    for n in names:
        m, t = split_name(n)
        x = curve_tensor(raw[m][t], render)
        assert x is not None, n
        items.append(x)
    z = features(model, dev, items)
    np.savez_compressed(f, z=z.numpy(), names=names)
    return z, names, y, tr, te


def mapE_features(model, dev, render="direct", registered_only=True):
    """Features of the map E indents with at least MIN_LEN points in the window, in test order; cached.
    With registered_only, restricted to the 624 indents of the SEM registration table (test 256 has no
    registered SEM position). Returns z, tests (int array), N (window length per returned test)."""
    f = CACHE / f"features_mapE_{render}.npz"
    if not f.exists():
        _mapE_features(model, dev, render, f)
    a = np.load(f)
    z, tests, N = torch.from_numpy(a["z"]), a["tests"], a["N"]
    if registered_only:
        k = np.isin(tests, pd.read_csv(SEM_TABLE).test.values)
        z, tests, N = z[torch.from_numpy(k)], tests[k], N[k]
    return z, tests, N


def _mapE_features(model, dev, render, f):
    raw = read_map("Map-E")
    tests, N, items = [], [], []
    for t in sorted(raw, key=int):
        d = clean(raw[t], use_force=(render == "mpl"))
        n = window(d)[0].size
        if n < MIN_LEN:
            continue
        tests.append(int(t)); N.append(n); items.append(curve_tensor(raw[t], render))
    z = features(model, dev, items)
    np.savez_compressed(f, z=z.numpy(), tests=np.array(tests), N=np.array(N))


def sem_table(tests=None):
    """Registered SEM reference for map E: sem_phase_WC, wc_fraction, H_GPa, RF_pWC, clear-phase flag."""
    F = pd.read_csv(SEM_TABLE).set_index("test")
    if tests is not None:
        F = F.loc[tests]
    F["clear"] = (F.wc_fraction < 0.2) | (F.wc_fraction > 0.8)
    return F


# ------------------------------------------------------------------ calibration
def sigmoid(q):
    return 1.0 / (1.0 + np.exp(-np.asarray(q, dtype=float)))


def fit_temperature(z, y):
    nll = lambda t: -(y * np.log(np.clip(sigmoid(z / t), 1e-12, 1))
                      + (1 - y) * np.log(np.clip(1 - sigmoid(z / t), 1e-12, 1))).mean()
    return minimize_scalar(nll, bounds=(0.05, 5000), method="bounded", options=dict(xatol=1e-3)).x


def fit_calibrators(z, y):
    t = fit_temperature(z, y)
    lr = LogisticRegression(C=1e6, max_iter=5000).fit(z[:, None], y)
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(z, y)
    apply = {"Temperature": lambda q: sigmoid(q / t), "Platt": lambda q: lr.predict_proba(q[:, None])[:, 1],
             "Isotonic": lambda q: iso.predict(q)}
    return t, lr, apply


def out_of_fold(z, y, seed=0):
    """Stratified 5-fold out-of-fold calibrated probabilities; also the fitted temperatures."""
    P = {"Uncalibrated": sigmoid(z), "Temperature": np.zeros(len(y)), "Platt": np.zeros(len(y)), "Isotonic": np.zeros(len(y))}
    Ts = []
    for a, b in StratifiedKFold(5, shuffle=True, random_state=seed).split(z, y):
        t, _, apply = fit_calibrators(z[a], y[a])
        Ts.append(float(t))
        for k in ("Temperature", "Platt", "Isotonic"):
            P[k][b] = apply[k](z[b])
    return P, Ts


def ece(p, y, bins=10):
    """Expected calibration error over equal-width bins."""
    q = np.clip((p * bins).astype(int), 0, bins - 1)
    return float(sum((q == k).mean() * abs(p[q == k].mean() - y[q == k].mean()) for k in range(bins) if (q == k).any()))


def compare(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return dict(max_abs_diff=float(np.abs(a - b).max()), mean_abs_diff=float(np.abs(a - b).mean()))
