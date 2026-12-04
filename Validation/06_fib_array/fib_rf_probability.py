"""WC probability of the stored PCA-Random Forest for the 20 FIB-sectioned indents.

The stored forest and PCA models (trained on FemtoTools maps A to D) are applied unchanged to the KLA iNano
curves. Because the KLA constant-strain-rate CSM samples depth sparsely and non-uniformly, each curve is
restricted to 20 <= hc <= 100 nm (H > 1e-3 GPa), sorted by contact depth, smoothed on its native points
(rolling median and Savitzky-Golay, window about 10% of the points, as in Pipelines/RF/functions.py),
interpolated onto a uniform 20-100 nm contact-depth axis with the length of the PCA input, and min-max
scaled to [0, 1]. The WC probability is then related to the surface and sub-surface WC area fractions.

Inputs : Data/FIB_array_5x5/KLA_iNano_WC20Co_5x5_FIB-sectioned_indents.xlsx
         Outputs/RF/trained_models/{random_forest_model.pkl, pca_stiff.pkl, pca_hard.pkl}
Outputs: Outputs/Validation/06_fib_array/fib_rf_probability.json
         Outputs/Validation/06_fib_array/fib_rf_probability_per_indent.csv
Article: Supplementary Section 13 (first paragraph), Supplementary Table 7 (last row).
Environment: exact RF stack (scikit-learn 1.5.0, NumPy 1.26.4), required to load the stored models.
"""
import json
import sys

import joblib
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

from _helpers import OUT, ROOT, XLSX, load_curve, load_index, spearman

sys.path.insert(0, str(ROOT / "Pipelines" / "RF"))
from functions import _minmax_01  # noqa: E402

M = ROOT / "Outputs" / "RF" / "trained_models"
clf = joblib.load(M / "random_forest_model.pkl")
pca_s, pca_h = joblib.load(M / "pca_stiff.pkl"), joblib.load(M / "pca_hard.pkl")
L = pca_h.components_.shape[1]


def smooth(v):
    n = len(v)
    win = int(max(5, n * 0.1))
    win += (win % 2 == 0)
    if win >= n:
        win = n - 1 if (n - 1) % 2 else n - 2
    m = pd.Series(v).rolling(win, center=True, min_periods=win // 2).median().bfill().ffill().to_numpy()
    return savgol_filter(m, win, 2, mode="interp")


OUT.mkdir(parents=True, exist_ok=True)
ix = load_index()
xl, grid, rows = pd.ExcelFile(XLSX), np.linspace(20, 100, L), {}
for t in ix.index:
    hc, h, s = load_curve(t, xl)
    m = (hc >= 20) & (hc <= 100) & (h > 1e-3)
    o = np.argsort(hc[m])
    x = hc[m][o]
    hn = _minmax_01(np.interp(grid, x, smooth(h[m][o])))
    sn = _minmax_01(np.interp(grid, x, smooth(s[m][o])))
    z = np.hstack([pca_s.transform(sn[None]), pca_h.transform(hn[None])])
    rows[t] = dict(n_points=int(m.sum()), P_WC=float(clf.predict_proba(z)[0][list(clf.classes_).index(1)]))
T = pd.DataFrame(rows).T.join(ix[["surface_wc_frac", "subsurface_wc_frac"]])
T.index.name = "indent"
res = {"n": int(len(T)), "pca_input_length": int(L), "min_points_20_100nm": int(T.n_points.min()),
       "P_WC_range": [round(float(T.P_WC.min()), 3), round(float(T.P_WC.max()), 3)],
       "rho_P_WC_vs_surface": spearman(T.P_WC, T.surface_wc_frac),
       "rho_P_WC_vs_subsurface": spearman(T.P_WC, T.subsurface_wc_frac)}
json.dump(res, open(OUT / "fib_rf_probability.json", "w"), indent=1)
T.round(4).to_csv(OUT / "fib_rf_probability_per_indent.csv")
print(json.dumps(res, indent=1))
