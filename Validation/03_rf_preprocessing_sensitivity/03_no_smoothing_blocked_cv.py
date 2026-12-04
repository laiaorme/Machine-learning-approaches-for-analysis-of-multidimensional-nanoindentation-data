"""Retraining the PCA-Random Forest without smoothing, under spatially blocked cross-validation.

On the evaluation map E, the PCA-Random Forest is trained on the phase of the registered SEM
micrograph (sem_phase_WC) and scored by 5-fold cross-validation over contiguous row bands
(GroupKFold), for the reference smoothing, for unsmoothed curves (both signals) and for an
unsmoothed hardness with smoothed stiffness. The forest seed is varied from 42 to 51.
Inputs:  Data/Map-E, Data/training_labels.xlsx (common curve length),
         Data/Map-E_per_indent_SEM_registration.csv
Output:  Outputs/Validation/03_rf_preprocessing_sensitivity/03_no_smoothing_blocked_cv.json
Supports: Supplementary Section 15 (retraining with no smoothing: ROC-AUC 0.79 under spatially
         blocked cross-validation, against about 0.77 with the default smoothing).
Environment: exact RF stack (scikit-learn 1.5.0, NumPy 1.26.4).
"""
import numpy as np

import _helpers as h

_, _, _, L = h.build()
E = h.map_e_table()
S0, H0, S1, H1, tests, yy = [], [], [], [], [], []
for t, lab in zip(E.test, E.sem_phase_WC.astype(int)):
    hc, H, S = h.curve("E", t)
    if len(hc) < 30:
        continue
    S0.append(h.ds(h.minmax(h.smooth(S)), L)); H0.append(h.ds(h.minmax(h.smooth(H)), L))
    S1.append(h.ds(h.minmax(S), L)); H1.append(h.ds(h.minmax(H), L))
    tests.append(t); yy.append(lab)
S0, H0, S1, H1, yy = map(np.array, (S0, H0, S1, H1, yy))
bands = h.row_bands_map_e(tests, 5)

variants = dict(default=[S0, H0], no_smoothing=[S1, H1], H_only_unsmoothed=[S0, H1])
o = dict(n=len(yy), bands=5, seeds=list(range(42, 52)))
for k, feats in variants.items():
    a = [h.blocked_cv_auc(feats, yy, bands, seed=s) for s in o["seeds"]]
    o[k] = dict(per_seed=a, mean=float(np.mean(a)), sd=float(np.std(a, ddof=1)))
h.save("03_no_smoothing_blocked_cv", o)
