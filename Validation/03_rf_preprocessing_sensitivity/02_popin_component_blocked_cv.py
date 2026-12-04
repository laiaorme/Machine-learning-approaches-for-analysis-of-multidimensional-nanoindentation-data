"""Phase information carried by the fine-scale (pop-in) component of the hardness curves.

On the evaluation map E, a PCA-Random Forest is trained on the phase of the registered SEM
micrograph (sem_phase_WC) and scored by 5-fold cross-validation over contiguous row bands
(GroupKFold). The fine-scale component is the residual r = H - smooth(H) of each hardness
curve, smooth() being the reference smoothing. Inputs compared:
  reference              smoothed, normalised stiffness and hardness curves
  residual_amplitude     r in GPa (amplitude retained)
  residual_relative      r / smooth(H)
  residual_shape         min-max normalised r (normalised shape)
  residual_shape_second_pass_H / _S
                         min-max normalised difference between the smoothed curve and the
                         curve after a second Savitzky-Golay pass (21 points, order 2)
  residual_sd            standard deviation of r and of r / smooth(H) (two scalars, no PCA)
Inputs:  Data/Map-E, Data/training_labels.xlsx (common curve length),
         Data/Map-E_per_indent_SEM_registration.csv
Output:  Outputs/Validation/03_rf_preprocessing_sensitivity/02_popin_component_blocked_cv.json
Supports: Supplementary Section 15 (fine-scale component: ROC-AUC 0.52 to 0.60 as a normalised
         shape, 0.87 for its amplitude).
Environment: exact RF stack (scikit-learn 1.5.0, NumPy 1.26.4).
"""
import numpy as np
from scipy.signal import savgol_filter

import _helpers as h

_, _, _, L = h.build()
E = h.map_e_table()
F = {k: [] for k in ("S", "H", "residual_amplitude", "residual_relative", "residual_shape",
                     "residual_shape_second_pass_H", "residual_shape_second_pass_S", "residual_sd")}
tests, yy = [], []
for t, lab in zip(E.test, E.sem_phase_WC.astype(int)):
    hc, H, S = h.curve("E", t)
    if len(hc) < 30:
        continue
    h1, s1 = h.smooth(H), h.smooth(S)
    r = H - h1
    F["S"].append(h.ds(h.minmax(s1), L)); F["H"].append(h.ds(h.minmax(h1), L))
    F["residual_amplitude"].append(h.ds(r, L)); F["residual_relative"].append(h.ds(r / h1, L))
    F["residual_shape"].append(h.ds(h.minmax(r), L))
    F["residual_shape_second_pass_H"].append(h.ds(h.minmax(h1 - savgol_filter(h1, 21, 2)), L))
    F["residual_shape_second_pass_S"].append(h.ds(h.minmax(s1 - savgol_filter(s1, 21, 2)), L))
    F["residual_sd"].append([np.std(r), np.std(r / h1)])
    tests.append(t); yy.append(lab)
F = {k: np.array(v) for k, v in F.items()}
yy = np.array(yy)
bands = h.row_bands_map_e(tests, 5)

o = dict(n=len(yy), bands=5, reference=h.blocked_cv_auc([F["S"], F["H"]], yy, bands))
for k in ("residual_amplitude", "residual_relative", "residual_shape",
          "residual_shape_second_pass_H", "residual_shape_second_pass_S"):
    o[k] = h.blocked_cv_auc([F[k]], yy, bands)
o["residual_sd"] = h.blocked_cv_auc([F["residual_sd"]], yy, bands, pca=False)
h.save("02_popin_component_blocked_cv", o)
