"""Shared helpers for the analyses of the 5 x 5 FIB-sectioned array (Supplementary Section 13).

Inputs (repository-relative):
    Data/FIB_array_5x5/KLA_iNano_WC20Co_5x5_FIB-sectioned_indents.xlsx  (Index sheet and Test N sheets)
    Data/FIB_array_5x5/FIB_images/*.tif                                   (FIB cross-sections)

Definitions used throughout:
    loading segment   rows of the CSM export up to the maximum DEPTH
    contact depth     hc = h - 0.75 P / S (Oliver-Pharr, Berkovich), in nm
    H_sh              mean CSM hardness for 20 <= hc < 50 nm
    H_dp              mean CSM hardness for 100 <= hc <= 140 nm
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
FIB = ROOT / "Data" / "FIB_array_5x5"
XLSX = FIB / "KLA_iNano_WC20Co_5x5_FIB-sectioned_indents.xlsx"
DEPTH_BAND_CSV = FIB / "per_indent_WC_fraction_by_depth_band.csv"
OUT = ROOT / "Outputs" / "Validation" / "06_fib_array"


def load_index():
    """Index sheet, one row per sectioned indent, indexed by indent (= Test sheet number)."""
    d = pd.read_excel(XLSX, sheet_name="Index")
    d.columns = ["indent", "image", "xsec_x", "surface_x", "surface_y",
                 "surface_wc_frac", "subsurface_wc_frac", "family"]
    d["xsec"] = d.image.str.extract(r"(corte\d)", expand=False)
    return d.set_index("indent")


def load_curve(test, xl=None):
    """Loading segment of Test N: contact depth hc (nm), hardness (GPa) and stiffness (N/m)."""
    d = pd.read_excel(xl if xl is not None else XLSX, sheet_name=f"Test {test}").iloc[1:]  # row 1 = units
    d = d.apply(pd.to_numeric, errors="coerce").dropna(subset=["DEPTH", "HARDNESS", "STIFFNESS", "LOAD"])
    d = d.iloc[:int(np.argmax(d.DEPTH.values)) + 1]
    hc = (d.DEPTH - 0.75 * d.LOAD * 1e-3 / d.STIFFNESS * 1e9).to_numpy(float)
    return hc, d.HARDNESS.to_numpy(float), d.STIFFNESS.to_numpy(float)


def window_hardness(tests):
    """DataFrame indexed by test with H_sh (20-50 nm) and H_dp (100-140 nm), in GPa."""
    xl = pd.ExcelFile(XLSX)
    rows = {}
    for t in tests:
        hc, h, _ = load_curve(t, xl)
        rows[t] = dict(H_sh=h[(hc >= 20) & (hc < 50)].mean(), H_dp=h[(hc >= 100) & (hc <= 140)].mean())
    return pd.DataFrame(rows).T


def spearman(a, b, nd=4):
    r, p = stats.spearmanr(a, b)
    return [round(float(r), 3), round(float(p), nd)]


def pixel_size_nm(tif):
    """Image pixel size (nm) from the Zeiss CZ_SEM TIFF tag (34118), 'Image Pixel Size = ... nm'."""
    tag = Image.open(tif).tag_v2.get(34118)
    s = tag.decode("latin-1", "ignore") if isinstance(tag, bytes) else str(tag)
    return float(re.search(r"Image Pixel Size\s*=\s*([\d.]+)\s*nm", s).group(1))
