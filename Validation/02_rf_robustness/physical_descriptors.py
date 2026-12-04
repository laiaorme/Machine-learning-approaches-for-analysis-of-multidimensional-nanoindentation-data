"""Physical descriptors of the loading curves as inputs to the Random Forest, in place of the PCA scores.

For each curve (20 to 100 nm contact depth, finite rows, H > 1 MPa, force > 0, at least 20 points;
smoothed as in the feature-based route) eight descriptors are computed:
  S^2/P at 30, 60 and 80 nm (GPa), its relative change between 30 and 80 nm,
  the slopes of log H and log S against log contact depth, H(30 nm)/H(80 nm),
  and the depth slope of the stiffness (linear fit, N/m per nm).
A Random Forest (300 trees, seed 42) is trained on the reference split with three descriptor sets
(S^2/P only, scale-free, all eight) and evaluated on the test partition and on map E against the SEM
phase (2000-resample intervals, seed 7). For all eight descriptors, paired DeLong tests on map E
against the reference PCA-Random Forest (RF_pWC), the network (CNN_pWC) and the depth-averaged
hardness (H_GPa), and Spearman correlations with the WC area fraction on the transition indents
(0.2 <= fraction <= 0.8) are reported.

Inputs: Data/Map-A..E, Data/training_labels.xlsx, Data/Map-E_per_indent_SEM_registration.csv.
Output: Outputs/Validation/02_rf_robustness/physical_descriptors.json
Article: Supplementary Section 9 and Supplementary Table 4 (rows 4 to 6: 0.828, 0.826, 0.855;
         P = 6.0e-7 against the PCA-Random Forest, 0.03 against the CNN, 9.9e-9 for the hardness;
         Spearman 0.50, 0.37, 0.39, 0.62 on 383 transition indents); Discussion of the main text.
Environment: exact RF stack (scikit-learn 1.5.0, NumPy 1.26.4).
"""
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

import _helpers as h

h.preload()
C = h.C
NAMES = ["S2P_30", "S2P_60", "S2P_80", "S2P_rel_30_80", "dlogH_dlogh", "dlogS_dlogh", "H30_over_H80", "dS_dh"]
SETS = {"S2P_only": [0, 1, 2, 3], "scale_free": [3, 4, 5, 6], "all_eight": list(range(8))}


def descriptors(key):
    a = h.raw(key)
    hc, H, S, P = a[:, C["Contact Depth"]] * 1000, a[:, C["Hardness"]] / 1000, a[:, C["Stiffness"]], a[:, C["Real Force"]]
    ok = np.isfinite(hc) & np.isfinite(H) & np.isfinite(S) & np.isfinite(P) & (hc >= 20) & (hc <= 100) & (H > 1e-3) & (P > 0)
    hc, H, S, P = hc[ok], H[ok], S[ok], P[ok]
    o = np.argsort(hc); hc, H, S, P = hc[o], H[o], S[o], P[o]
    if len(hc) < 20:
        return None
    s2p = S ** 2 / (P * 1e-6) / 1e9              # (N/m)^2 / N = Pa -> GPa
    at = lambda v, d: float(np.interp(d, hc, h.smooth(v)))
    lh = np.polyfit(np.log(hc), np.log(h.smooth(H)), 1)[0]
    ls = np.polyfit(np.log(hc), np.log(h.smooth(S)), 1)[0]
    return [at(s2p, 30), at(s2p, 60), at(s2p, 80), (at(s2p, 80) - at(s2p, 30)) / at(s2p, 30), lh, ls, at(H, 30) / at(H, 80),
            np.polyfit(hc, h.smooth(S), 1)[0]]


XS, XH, lab, L = h.build(); y = lab.label.values; tr, te = h.split(y)
E = h.map_e(); T = E.index.values; ys = E.sem_phase_WC.values.astype(int); wc = E.wc_fraction.values
D = [descriptors(k) for k in lab.key]; DE = [descriptors(f"E_{t}") for t in T]
assert all(d is not None for d in D) and all(d is not None for d in DE)
X, XE = np.array(D), np.array(DE)
o = dict(env=h.env(), n_labelled=len(X), n_mapE=len(XE), descriptors=NAMES, sets={k: [NAMES[i] for i in v] for k, v in SETS.items()})

res, pE = {}, {}
for nm, cols in SETS.items():
    c = h.rf().fit(X[tr][:, cols], y[tr])
    pt = c.predict_proba(X[te][:, cols])[:, 1]; pE[nm] = c.predict_proba(XE[:, cols])[:, 1]
    res[nm] = dict(test_auc=roc_auc_score(y[te], pt), test_auc_ci=h.boot_auc_ci(y[te], pt, 2000, 7), test_accuracy=float(((pt >= 0.5) == y[te]).mean()),
                   mapE_auc=roc_auc_score(ys, pE[nm]), mapE_auc_ci=h.boot_auc_ci(ys, pE[nm], 2000, 7))
o["random_forest_on_descriptors"] = res

pD, rf_, cnn, H = pE["all_eight"], E.RF_pWC.values, E.CNN_pWC.values, E.H_GPa.values
o["mapE_reference_auc"] = dict(PCA_RF=roc_auc_score(ys, rf_), CNN=roc_auc_score(ys, cnn), H=roc_auc_score(ys, H))
o["paired_delong_mapE"] = dict(descriptors_vs_PCA_RF=h.delong(ys, pD, rf_), descriptors_vs_CNN=h.delong(ys, pD, cnn), H_vs_descriptors=h.delong(ys, H, pD))
trn = (wc >= 0.2) & (wc <= 0.8)
o["spearman_wc_fraction_transition"] = dict(n=int(trn.sum()), **{k: float(spearmanr(v[trn], wc[trn])[0]) for k, v in
                                                                 dict(descriptors=pD, PCA_RF=rf_, CNN=cnn, H=H).items()})
ci = lambda c: f"[{c[0]:.3f}, {c[1]:.3f}]"
o["article"] = {**{f"Table 4 {k}": f'{v["test_auc"]:.3f} {ci(v["test_auc_ci"])}; {v["mapE_auc"]:.3f} {ci(v["mapE_auc_ci"])}' for k, v in res.items()},
                "P vs PCA-RF": f'{o["paired_delong_mapE"]["descriptors_vs_PCA_RF"]["P"]:.1e}', "P vs CNN": f'{o["paired_delong_mapE"]["descriptors_vs_CNN"]["P"]:.2f}',
                "P H vs descriptors": f'{o["paired_delong_mapE"]["H_vs_descriptors"]["P"]:.1e}',
                "Spearman descriptors / RF / CNN / H": " / ".join(f'{o["spearman_wc_fraction_transition"][k]:.2f}' for k in ["descriptors", "PCA_RF", "CNN", "H"])}
h.save("physical_descriptors", o)
