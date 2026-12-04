"""WC area fraction in depth bands below each sectioned impression, measured on the FIB cross-sections.

Builds Data/FIB_array_5x5/per_indent_WC_fraction_by_depth_band.csv from the deposited FIB images and the
KLA iNano curves, and compares the result with the deposited file. For each cross-section (corte1-4):
  1. pixel size from the Zeiss TIFF tag (corte1 9.933, corte2 11.43, corte3 and corte4 9.831 nm/px; the
     images are tilt-corrected, so depths on the face are true scale); rows >= 680 (data bar) are ignored;
  2. top edge of the cut face y_e(x): largest bright-to-dark step of the Gaussian-smoothed image
     (sigma 2 px) within +-40 px of the mean edge row, median-filtered over 9 px. On corte2 two narrow
     upward excursions of the traced edge are replaced by the local edge level (61 px median), so that
     the impression dips, which go down, are kept;
  3. WC / binder segmentation: Otsu threshold of the face pixels only (from 4 px to 1 um below the edge,
     x = 100 to 999 px), applied to the image after a 5-pixel median filter (WC = brighter than threshold);
  4. WC area fraction in the depth bands 0-0.25, 0.25-0.5, 0.5-1.0, 0-1.0 and 0.25-1.0 um below the edge
     (+4 px), within half-widths of 0.3, 0.5 and 0.7 um of the impression;
  5. along the impression axis (+-0.1 um, 2 um profile): phase of the top 50 nm (top_phase: WC if the mean
     WC indicator over the first 50 nm below the edge exceeds 0.5, otherwise binder) and the depth (um,
     from the edge) of the first change to the other phase (empty if none within 2 um).
Impression positions: Index sheet for corte1, corte3 and corte4 (they coincide with the dips of the traced
edge); for corte2 the dips of the traced edge, 209, 367, 518, 860 px, and 689 px interpolated on the
2 um pitch, assigned in x order to indents 2, 9, 12, 19, 22.

Inputs : Data/FIB_array_5x5/FIB_images/corte*.tif, Data/FIB_array_5x5/KLA_iNano_WC20Co_5x5_FIB-sectioned_indents.xlsx
Outputs: Outputs/Validation/06_fib_array/per_indent_WC_fraction_by_depth_band_recomputed.csv
         Outputs/Validation/06_fib_array/fib_section_depth_bands_check.json
Article: Supplementary Section 13 (second paragraph, measurement of the cut faces), Supplementary Table 8.
Environment: exact RF stack (NumPy/SciPy/Pillow only).
"""
import json

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage as ndi

from _helpers import DEPTH_BAND_CSV, FIB, OUT, load_index, pixel_size_nm, window_hardness

BAR = 680
BANDS = [(0.0, 0.25), (0.25, 0.5), (0.5, 1.0), (0.0, 1.0), (0.25, 1.0)]
CORTE2_X = {2: 209, 9: 367, 12: 518, 19: 689, 22: 860}


def load_section(name, path):
    im = np.asarray(Image.open(path).convert("L"), float)
    px = pixel_size_nm(path)
    g = ndi.gaussian_filter(im[:BAR], 2.0)
    dy = np.diff(g, axis=0)
    y0 = int(np.argmin(dy[:, 100:900].mean(axis=1)))
    ye = np.array([y0 - 40 + int(np.argmin(dy[max(y0 - 40, 0):y0 + 40, x])) for x in range(im.shape[1])], float)
    ye = ndi.median_filter(ye, 9)
    if name == "corte2":
        tr = ndi.median_filter(ye, 61)
        ye = np.where(ye < tr - 4, tr, ye)
    face = np.concatenate([im[int(ye[x]) + 4:min(int(ye[x]) + 4 + int(1e3 / px), BAR), x] for x in range(100, 1000)])
    h, e = np.histogram(face, 256, (0, 256))
    p, c = h / h.sum(), (e[:-1] + e[1:]) / 2
    w, m = np.cumsum(p), np.cumsum(p * c)
    thr = c[np.argmax((m[-1] * w - m) ** 2 / np.where((w > 0) & (w < 1), w * (1 - w), np.inf))]
    return ndi.median_filter(im, 5) > thr, ye, px


def band(sec, x0, a, b, hw_um):
    wc, ye, px = sec
    hw = int(hw_um * 1e3 / px)
    v = np.concatenate([wc[int(ye[x]) + 4 + int(a * 1e3 / px):min(int(ye[x]) + 4 + int(b * 1e3 / px), BAR), x]
                        for x in range(int(x0) - hw, min(int(x0) + hw, wc.shape[1]))])
    return float(v.mean())


def axis_profile(sec, x0):
    wc, ye, px = sec
    hw, n_max = int(0.1e3 / px), int(2.0e3 / px)
    cols = [wc[int(ye[x]) + 4:BAR, x][:n_max] for x in range(int(x0) - hw, int(x0) + hw)]
    n = min(len(c) for c in cols)
    prof = np.array([c[:n] for c in cols], float).mean(0)
    top = prof[:int(0.05e3 / px) + 1].mean() > 0.5
    ch = np.where((prof > 0.5) != top)[0]
    return ("WC" if top else "binder"), (round(float((ch[0] + 4) * px / 1e3), 3) if len(ch) else np.nan)


ix = load_index()
SEC = {k: load_section(k, FIB / ix.image[ix.xsec == k].iloc[0]) for k in sorted(ix.xsec.unique())}
T = window_hardness(ix.index).join(ix[["xsec", "xsec_x", "surface_wc_frac", "subsurface_wc_frac"]])
T["x_used"] = [float(CORTE2_X.get(i, r.xsec_x)) for i, r in T.iterrows()]
for hw in (0.3, 0.5, 0.7):
    for a, b in BANDS:
        T[f"wc_{a}-{b}_hw{hw}"] = [band(SEC[r.xsec], r.x_used, a, b, hw) for _, r in T.iterrows()]
T[["top_phase", "first_change_um"]] = [axis_profile(SEC[r.xsec], r.x_used) for _, r in T.iterrows()]
T["ratio_dp_sh"] = T.H_dp / T.H_sh
T = T.round(3)
OUT.mkdir(parents=True, exist_ok=True)
T.to_csv(OUT / "per_indent_WC_fraction_by_depth_band_recomputed.csv")

D = pd.read_csv(DEPTH_BAND_CSV, index_col=0)
num = [c for c in D.columns if c not in ("xsec", "top_phase")]
diff = (T[num].astype(float) - D[num].astype(float)).abs()
same_nan = T[num].isna().eq(D[num].isna()).all().all()
res = {"pixel_size_nm": {k: v[2] for k, v in SEC.items()},
       "columns_compared": len(num) + 2,
       "max_abs_diff_numeric": float(np.nanmax(diff.to_numpy())),
       "missing_values_identical": bool(same_nan),
       "top_phase_identical": bool((T.top_phase == D.top_phase).all()),
       "xsec_identical": bool((T.xsec == D.xsec).all())}
json.dump(res, open(OUT / "fib_section_depth_bands_check.json", "w"), indent=1)
print(json.dumps(res, indent=1))
