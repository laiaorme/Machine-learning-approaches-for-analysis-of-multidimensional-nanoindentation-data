"""Sensitivity of the trained PCA-Random Forest to the smoothing of its input curves.

The deposited forest is applied unchanged to the 624 curves of the evaluation map E with
(a) the reference preprocessing, (b) an additional Savitzky-Golay pass (21 points, order 2,
about 8 nm) on the smoothed hardness only and on both smoothed curves, which suppresses
discrete pop-in events and other fine-scale structure, and (c) no smoothing (raw curves,
min-max normalised). For each variant: ROC-AUC against the phase of the registered SEM
micrograph (sem_phase_WC) and mean absolute change of the WC probability.
Inputs:  Data/Map-E, Data/training_labels.xlsx (for the common curve length),
         Data/Map-E_per_indent_SEM_registration.csv, Outputs/RF/trained_models/*.pkl
Output:  Outputs/Validation/03_rf_preprocessing_sensitivity/01_trained_forest_smoothing.json
Supports: Supplementary Section 15 (second smoothing pass: ROC-AUC 0.784 to 0.783, mean change
         of the WC probability 0.011; unsmoothed input: ROC-AUC 0.70, mean change 0.26);
         Methods Section 3.1.
Environment: exact RF stack (scikit-learn 1.5.0, NumPy 1.26.4).
"""
import numpy as np
from scipy.signal import savgol_filter
from sklearn.metrics import roc_auc_score

import _helpers as h

_, _, _, L = h.build()
M = h.stored_model()
E = h.map_e_table()
ys = E.sem_phase_WC.values.astype(int)

V = {k: ([], []) for k in ("reference", "second_pass_H", "second_pass_H_and_S", "unsmoothed")}
for t in E.test:
    hc, H, S = h.curve("E", t)
    h1, s1 = h.smooth(H), h.smooth(S)
    h2, s2 = savgol_filter(h1, 21, 2), savgol_filter(s1, 21, 2)
    for k, (s, hh) in dict(reference=(s1, h1), second_pass_H=(s1, h2), second_pass_H_and_S=(s2, h2),
                          unsmoothed=(S, H)).items():
        V[k][0].append(h.ds(h.minmax(s), L)); V[k][1].append(h.ds(h.minmax(hh), L))

P = {k: h.proba(M, np.vstack(a), np.vstack(b)) for k, (a, b) in V.items()}
o = dict(n=len(ys), L=int(L))
for k, p in P.items():
    o[k] = dict(roc_auc=float(roc_auc_score(ys, p)), mean_abs_dP=float(np.abs(p - P["reference"]).mean()))
o["reference_matches_published_RF_pWC"] = float(np.abs(P["reference"] - E.RF_pWC.values).max())
h.save("01_trained_forest_smoothing", o)
