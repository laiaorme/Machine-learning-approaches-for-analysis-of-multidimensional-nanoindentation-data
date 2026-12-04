"""Consistency check of the inputs used by the preprocessing-sensitivity analyses.

Computes:
  (1) the largest difference between the smoothed, normalised curves of _helpers.processed()
      and those of Pipelines/RF/functions.process_test_file, over the labelled curves and
      the evaluation map E;
  (2) whether the class-balanced partition reproduces Outputs/RF/test_set_results/test_split.csv;
  (3) whether the deposited forest reproduces the WC probabilities of map E
      (Data/Map-E_per_indent_SEM_registration.csv, column RF_pWC), and whether a forest
      retrained on the training partition is identical to it on map E.
Inputs:  Data/Map-A..Map-E, Data/training_labels.xlsx, Data/Map-E_per_indent_SEM_registration.csv,
         Outputs/RF/trained_models/*.pkl, Outputs/RF/test_set_results/test_split.csv
Output:  Outputs/Validation/03_rf_preprocessing_sensitivity/00_check_preprocessing.json
Supports: Methods Section 3.1 (preprocessing of the feature-based route); prerequisite of the
         other scripts of this folder.
Environment: exact RF stack (scikit-learn 1.5.0, NumPy 1.26.4).
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import _helpers as h

lab = h.labels()
E = h.map_e_table()
keys = [(m, t) for m, t in zip(lab["map"], lab.t)] + [("E", t) for t in E.test]
dmax, none_both, none_mismatch = 0.0, 0, 0
for m, t in keys:
    a = h.processed(m, t)
    b = h.F.process_test_file(h._files(m)[t], depth_min_nm=20.0, depth_max_nm=100.0)
    if a is None or b is None:
        none_both += int(a is None and b is None); none_mismatch += int((a is None) != (b is None))
        continue
    dmax = max(dmax, float(np.abs(a[0] - b[0]).max()), float(np.abs(a[1] - b[1]).max()))

XS, XH, L2, L = h.build()
y = L2.label.values
tr, te = h.split(L2)
ref = pd.read_csv(h.RF_OUT / "test_set_results" / "test_split.csv")
M = h.stored_model()
XSE, XHE, TE = h.map_matrix("E", L)
p_stored = h.proba(M, XSE, XHE)
p_refit = h.proba(h.fit(XS[tr], XH[tr], y[tr]), XSE, XHE)
Ei = E.set_index("test").loc[TE]
h.save("00_check_preprocessing", dict(
    curves_compared=len(keys) - none_both - none_mismatch, curves_failed_both=none_both,
    curves_failed_one_only=none_mismatch, max_abs_difference=dmax,
    n_labelled_valid=len(y), L=int(L), n_train=len(tr), n_test=len(te),
    test_split_matches=bool(set(L2.test_name.iloc[te]) == set(ref.test_name.astype(str).str.strip())),
    n_mapE=len(TE), mapE_stored_vs_published_max_abs=float(np.abs(p_stored - Ei.RF_pWC.values).max()),
    mapE_refit_vs_stored_max_abs=float(np.abs(p_refit - p_stored).max()),
    mapE_auc_stored=float(roc_auc_score(Ei.sem_phase_WC.astype(int), p_stored))))
