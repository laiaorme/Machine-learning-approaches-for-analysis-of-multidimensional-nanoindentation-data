"""Effect of an area-function error on the trained PCA-Random Forest.

Every hardness curve of the evaluation map E is recomputed with a perturbed contact area
A'(hc) = A(hc) [1 + eps (20 nm / hc)^q], i.e. H' = H / (1 + eps (20 nm / hc)^q), which
reproduces the signature of tip blunting: relative error eps at 20 nm decaying with depth
(q = 1 or 2). The contact stiffness is unchanged. The deposited forest is applied without
retraining, with the reference smoothing and normalisation. Reported per perturbation:
ROC-AUC against the SEM phase, mean |dP| of the WC probability, fraction of indents whose
phase (P >= 0.5) changes, and the signed mean change of P by local WC area fraction.
Inputs:  Data/Map-E, Data/training_labels.xlsx (common curve length),
         Data/Map-E_per_indent_SEM_registration.csv, Outputs/RF/trained_models/*.pkl
Output:  Outputs/Validation/03_rf_preprocessing_sensitivity/06_area_function_perturbation.json
Supports: Supplementary Table 3 (RF columns: +/-10%: ROC-AUC change <= 0.011, phase changed
         3 to 7%; +/-20%: change about 0.02, phase changed 6 to 10.1%, 63 of 624 indents);
         SI Section 8 (phase change about 10% at most); main-text limitations paragraph.
Environment: exact RF stack (scikit-learn 1.5.0, NumPy 1.26.4).
"""
import numpy as np
from sklearn.metrics import roc_auc_score

import _helpers as h

_, _, _, L = h.build()
M = h.stored_model()
E = h.map_e_table()
ys = E.sem_phase_WC.values.astype(int)
wc = E.wc_fraction.values
hi, lo = wc > 0.8, wc < 0.2
C = {t: h.curve("E", t) for t in E.test}
SS = np.vstack([h.ds(h.minmax(h.smooth(C[t][2])), L) for t in E.test])
HH0 = np.vstack([h.ds(h.minmax(h.smooth(C[t][1])), L) for t in E.test])
base = h.proba(M, SS, HH0)
o = dict(n=len(ys), reference_auc=float(roc_auc_score(ys, base)))
for eps in (-0.2, -0.1, 0.1, 0.2, 0.4):
    for q in (1, 2):
        HH = np.vstack([h.ds(h.minmax(h.smooth(C[t][1] / (1 + eps * (20.0 / C[t][0]) ** q))), L) for t in E.test])
        p = h.proba(M, SS, HH); d = p - base
        flip = (p >= 0.5) != (base >= 0.5)
        o[f"eps{eps:+.1f}_q{q}"] = dict(
            area_error_at_100nm=eps * 0.2 ** q, roc_auc=float(roc_auc_score(ys, p)),
            delta_auc=float(roc_auc_score(ys, p) - o["reference_auc"]), mean_abs_dP=float(np.abs(d).mean()),
            phase_changed_frac=float(flip.mean()), phase_changed_n=int(flip.sum()),
            to_binder_frac=float(((base >= 0.5) & (p < 0.5)).mean()), to_WC_frac=float(((base < 0.5) & (p >= 0.5)).mean()),
            mean_dP=float(d.mean()), mean_dP_wc_gt_0p8=float(d[hi].mean()), mean_dP_wc_lt_0p2=float(d[lo].mean()),
            mean_dP_transition=float(d[~hi & ~lo].mean()))
h.save("06_area_function_perturbation", o)
