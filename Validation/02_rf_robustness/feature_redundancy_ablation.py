"""Redundancy of the hardness and stiffness features and the effect of removing either input.

Computes:
  - correlation between the 10 hardness and 10 stiffness PCA scores of the 861 training curves
    (stored PCA objects) and the variance inflation factors of the 20 features (diagonal of the
    inverse correlation matrix);
  - the per-curve Pearson correlation between the normalised hardness and stiffness curves, by class;
  - Random Forests (300 trees, seed 42, same split) on the hardness scores only, the stiffness scores
    only and both: test ROC-AUC and map-E ROC-AUC against the SEM phase, with 2000-resample intervals
    (seed 7);
  - paired DeLong tests of the reference model (hardness and stiffness) against each single input.

Inputs: Data/Map-A..E, Data/training_labels.xlsx, Data/Map-E_per_indent_SEM_registration.csv,
        Outputs/RF/trained_models/pca_{hard,stiff}.pkl.
Output: Outputs/Validation/02_rf_robustness/feature_redundancy_ablation.json
Article: Supplementary Section 9 and Supplementary Table 4 (rows 1 to 3); Section 3.1 of the main text
         (VIF 1.04 to 1.97; test ROC-AUC 0.962 -> 0.992, P = 0.002; map E 0.746 -> 0.784, P = 3.5e-5).
Environment: exact RF stack (scikit-learn 1.5.0, NumPy 1.26.4).
"""
import joblib
import numpy as np
from sklearn.metrics import roc_auc_score

import _helpers as h

h.preload()
o = dict(env=h.env())
XS, XH, lab, L = h.build(); y = lab.label.values; tr, te = h.split(y)
E = h.map_e(); ys = E.sem_phase_WC.values.astype(int)
XSE, XHE, TE = h.map_matrix("E", L); assert np.array_equal(TE, E.index.values)

# correlation and VIF of the training scores (stored PCA)
M = h.OUT_RF / "trained_models"
ps0, ph0 = joblib.load(M / "pca_stiff.pkl"), joblib.load(M / "pca_hard.pkl")
Cm = np.corrcoef(np.hstack([ph0.transform(XH[tr]), ps0.transform(XS[tr])]).T)
cr = Cm[:10, 10:]; vif = np.diag(np.linalg.inv(Cm))
o["correlation_vif"] = dict(max_abs_corr_H_S=float(np.abs(cr).max()), mean_abs_corr_H_S=float(np.abs(cr).mean()),
                           vif_min=float(vif.min()), vif_max=float(vif.max()), vif_median=float(np.median(vif)))

# per-curve correlation of the normalised hardness and stiffness curves
rc = np.array([np.corrcoef(XH[i], XS[i])[0, 1] for i in range(len(y))])
o["per_curve_corr_H_S"] = {c: dict(median=float(np.median(rc[y == k])), q25=float(np.percentile(rc[y == k], 25)), q75=float(np.percentile(rc[y == k], 75)))
                           for c, k in [("WC", 1), ("binder", 0)]}

# ablation: same PCA, forest on hardness, stiffness, or both
m0 = h.fit(XS[tr], XH[tr], y[tr]); ps, ph = m0[1], m0[2]
P = {}
for nm, f in [("H_only", lambda a, b: ph.transform(b)), ("S_only", lambda a, b: ps.transform(a))]:
    c = h.rf().fit(f(XS[tr], XH[tr]), y[tr])
    P[nm] = (c.predict_proba(f(XS[te], XH[te]))[:, 1], c.predict_proba(f(XSE, XHE))[:, 1])
P["H_and_S_reference"] = (h.proba(m0, XS[te], XH[te]), h.proba(m0, XSE, XHE))
o["ablation"] = {nm: dict(test_auc=roc_auc_score(y[te], pt), test_auc_ci=h.boot_auc_ci(y[te], pt, 2000, 7),
                          mapE_auc=roc_auc_score(ys, pe), mapE_auc_ci=h.boot_auc_ci(ys, pe, 2000, 7)) for nm, (pt, pe) in P.items()}
ref = P["H_and_S_reference"]
o["paired_delong"] = {f"test_HS_vs_{k}": h.delong(y[te], ref[0], P[f"{k}_only"][0]) for k in "HS"} | \
                     {f"mapE_HS_vs_{k}": h.delong(ys, ref[1], P[f"{k}_only"][1]) for k in "HS"}

f3 = lambda v: f"{v:.3f}"
ci = lambda c: f"[{c[0]:.3f}, {c[1]:.3f}]"
o["article"] = {"VIF range": f'{o["correlation_vif"]["vif_min"]:.2f} to {o["correlation_vif"]["vif_max"]:.2f}',
                "max / mean |corr|": f'{o["correlation_vif"]["max_abs_corr_H_S"]:.2f} / {o["correlation_vif"]["mean_abs_corr_H_S"]:.2f}',
                "per-curve r median WC / binder": f'{o["per_curve_corr_H_S"]["WC"]["median"]:.2f} / {o["per_curve_corr_H_S"]["binder"]["median"]:.2f}',
                "binder IQR": f'{o["per_curve_corr_H_S"]["binder"]["q25"]:.2f} to {o["per_curve_corr_H_S"]["binder"]["q75"]:.2f}',
                **{f"Table 4 {k}": f'{f3(v["test_auc"])} {ci(v["test_auc_ci"])}; {f3(v["mapE_auc"])} {ci(v["mapE_auc_ci"])}' for k, v in o["ablation"].items()},
                "P test (H+S vs H)": f'{o["paired_delong"]["test_HS_vs_H"]["P"]:.3f}', "P map E (H+S vs H)": f'{o["paired_delong"]["mapE_HS_vs_H"]["P"]:.1e}'}
h.save("feature_redundancy_ablation", o)
