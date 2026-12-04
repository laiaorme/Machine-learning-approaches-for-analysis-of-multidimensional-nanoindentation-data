"""Shared helpers for the map E SEM registration scripts.

Image loading, pixel size from the Zeiss TIFF header, Otsu threshold on the
8-bit histogram, and the WC area fraction in square windows centred on given
pixel positions.

Inputs (repository-relative):
    Data/SEM images/Plane/WC20Co_mapE_0.tif
    Data/SEM images/Labeled/Map_E.png
    Data/Map-E_per_indent_SEM_registration.csv

Environment: exact RF stack (NumPy 1.26.4, SciPy, Pillow, pandas).
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

Image.MAX_IMAGE_PIXELS = None

ROOT = Path(__file__).resolve().parents[2]
_SEM = ROOT / "Data" / "SEM images"
if not _SEM.is_dir():  # SEM images.zip unpacked at the root instead of inside Data/
    _SEM = ROOT / "SEM images"
PLANE = _SEM / "Plane" / "WC20Co_mapE_0.tif"
LABELED = _SEM / "Labeled" / "Map_E.png"
REGISTRATION_CSV = ROOT / "Data" / "Map-E_per_indent_SEM_registration.csv"
OUT = ROOT / "Outputs" / "Validation" / "07_sem_registration"

N_GRID = 25          # 25 x 25 indents
PITCH_UM = 2.0       # nominal indent spacing
WIN_PX = 72          # 72 px = 1.6 um square window at 22.16 nm/px


def load_gray(path):
    """8-bit grey-level image as float32 array."""
    return np.asarray(Image.open(path).convert("L")).astype(np.float32)


def pixel_size_um(tif_path):
    """Pixel size (um) from the 'Image Pixel Size' entry of the Zeiss TIFF header."""
    raw = Path(tif_path).read_bytes()
    m = re.search(rb"Image Pixel Size = ([\d.]+) (\w+)", raw)
    value, unit = float(m.group(1)), m.group(2).decode()
    return value * {"nm": 1e-3, "um": 1.0, "\xb5m": 1.0}[unit]


def otsu_threshold(img):
    """Otsu threshold on the 256-bin grey-level histogram (integer level)."""
    h, _ = np.histogram(img, 256, (0, 256))
    p = h / h.sum()
    om = np.cumsum(p)
    mu = np.cumsum(p * np.arange(256))
    sb = (mu[-1] * om - mu) ** 2 / np.maximum(om * (1 - om), 1e-12)
    return int(np.nanargmax(sb))


def window_fraction(mask, positions, win=WIN_PX):
    """Fraction of True pixels of `mask` in a win x win window centred on each (x, y).

    Windows that leave the image are returned as NaN.
    """
    ii = np.pad(mask.astype(np.int64), ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    out = np.full(len(positions), np.nan)
    for i, (x, y) in enumerate(positions):
        x0, y0 = int(round(x - win / 2)), int(round(y - win / 2))
        if x0 < 0 or y0 < 0 or x0 + win >= ii.shape[1] or y0 + win >= ii.shape[0]:
            continue
        out[i] = (ii[y0 + win, x0 + win] - ii[y0, x0 + win] - ii[y0 + win, x0] + ii[y0, x0]) / win ** 2
    return out


def grid_index():
    """Lattice indices (row, col) of the 625 grid sites, row-major."""
    rr, cc = np.meshgrid(np.arange(N_GRID), np.arange(N_GRID), indexing="ij")
    return rr.ravel().astype(float), cc.ravel().astype(float)


def load_registration_table():
    """Deposited per-indent table of map E (624 indents)."""
    return pd.read_csv(REGISTRATION_CSV)
