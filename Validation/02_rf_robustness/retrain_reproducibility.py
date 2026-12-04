"""Retraining reproducibility of the reference PCA-Random Forest and its dependence on the forest seed.

Computes:
  1. the labelled matrices (1077 curves, 169 points, 20 to 100 nm) and the class-wise 80/20 split
     (seed 42), checked against Outputs/RF/test_set_results/{train,test}_split.csv;
  2. the stored model (Outputs/RF/trained_models/*.pkl) on the test partition (216 curves) and on the
     624 registered indents of map E: accuracy, ROC-AUC, Brier score, ROC-AUC against the SEM phase;
  3. a model retrained with the reference settings, compared with the stored PCA components and with
     the stored probabilities (test partition and map E), and with RF_pWC of
     Data/Map-E_per_indent_SEM_registration.csv;
  4. forests grown with seeds 0 to 19 on the same PCA features: mean and standard deviation of the
     map-E ROC-AUC, test accuracy and ROC-AUC, and the adjusted Rand index between the hard map-E labels.

Inputs: Data/Map-A..E, Data/training_labels.xlsx, Data/Map-E_per_indent_SEM_registration.csv,
        Outputs/RF/trained_models, Outputs/RF/test_set_results.
Output: Outputs/Validation/02_rf_robustness/retrain_reproducibility.json
Article: Supplementary Section 7 (retraining reproduces the reference forest exactly; other seeds
         0.781 +/- 0.002); Table 3 of the main text (PCA + Random Forest robustness, ARI about 0.93).
Environment: exact RF stack (scikit-learn 1.5.0, NumPy 1.26.4); the stored pickles require it.
"""
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, adjusted_rand_score, brier_score_loss, roc_auc_score

import _helpers as h

h.preload()
o = dict(env=h.env())
XS, XH, lab, L = h.build(); y = lab.label.values; tr, te = h.split(y)
o["n"] = dict(L=int(L), labelled=len(y), train=len(tr), test=len(te), test_WC=int(y[te].sum()), test_binder=int((1 - y[te]).sum()))

# split against the deposited partition files
dep_te = pd.read_csv(h.OUT_RF / "test_set_results" / "test_split.csv").test_name.str.strip().tolist()
dep_tr = pd.read_csv(h.OUT_RF / "test_set_results" / "train_split.csv").test_name.str.strip().tolist()
o["split_matches_deposit"] = dict(test=lab.test_name.values[te].tolist() == dep_te, train=set(lab.test_name.values[tr]) == set(dep_tr),
                                  deposit_n_train=len(dep_tr), deposit_n_test=len(dep_te))

E = h.map_e(); T = E.index.values; ys = E.sem_phase_WC.values.astype(int)
XSE, XHE, TE = h.map_matrix("E", L); assert np.array_equal(TE, T)

# stored model
M = h.OUT_RF / "trained_models"
stored = (joblib.load(M / "random_forest_model.pkl"), joblib.load(M / "pca_stiff.pkl"), joblib.load(M / "pca_hard.pkl"))
pt0, pe0 = h.proba(stored, XS[te], XH[te]), h.proba(stored, XSE, XHE)
yp0 = stored[0].predict(h.features(stored, XS[te], XH[te]))
o["stored"] = dict(test_accuracy=accuracy_score(y[te], yp0), test_auc=roc_auc_score(y[te], pt0), test_brier=brier_score_loss(y[te], pt0),
                   mapE_auc=roc_auc_score(ys, pe0), mapE_max_abs_diff_to_RF_pWC=float(np.abs(pe0 - E.RF_pWC.values).max()))

# retrained with the reference settings
m = h.fit(XS[tr], XH[tr], y[tr])
pt, pe = h.proba(m, XS[te], XH[te]), h.proba(m, XSE, XHE)
o["retrained_vs_stored"] = dict(
    pca_S_components_max_abs_diff=float(np.abs(np.abs(m[1].components_) - np.abs(stored[1].components_)).max()),
    pca_H_components_max_abs_diff=float(np.abs(np.abs(m[2].components_) - np.abs(stored[2].components_)).max()),
    test_identical=f"{int((pt == pt0).sum())}/{len(pt)}", mapE_identical=f"{int((pe == pe0).sum())}/{len(pe)}",
    mapE_identical_to_RF_pWC=f"{int(np.isclose(pe, E.RF_pWC.values, atol=1e-12, rtol=0).sum())}/{len(pe)}",
    test_auc=roc_auc_score(y[te], pt), mapE_auc=roc_auc_score(ys, pe))

# forest seeds 0..19 on the PCA features of the reference split (training scores from fit_transform, as in h.fit)
from sklearn.decomposition import PCA
Ztr = np.hstack([PCA(10, random_state=h.SEED).fit_transform(XS[tr]), PCA(10, random_state=h.SEED).fit_transform(XH[tr])])
Zte, ZE = h.features(m, XS[te], XH[te]), h.features(m, XSE, XHE)
PP, auc_t, auc_e, acc = [], [], [], []
for s in range(20):
    c = h.rf(s).fit(Ztr, y[tr]); p = c.predict_proba(ZE)[:, 1]; PP.append(p)
    auc_e.append(roc_auc_score(ys, p)); auc_t.append(roc_auc_score(y[te], c.predict_proba(Zte)[:, 1])); acc.append(accuracy_score(y[te], c.predict(Zte)))
PP = np.array(PP)
ari = [adjusted_rand_score(PP[i] >= 0.5, PP[j] >= 0.5) for i in range(20) for j in range(i)]
o["forest_seeds_0_19"] = dict(mapE_auc_mean=float(np.mean(auc_e)), mapE_auc_sd=float(np.std(auc_e, ddof=1)), mapE_auc_range=[min(auc_e), max(auc_e)],
                              test_auc_mean=float(np.mean(auc_t)), test_auc_sd=float(np.std(auc_t, ddof=1)),
                              test_acc_mean=float(np.mean(acc)), test_acc_sd=float(np.std(acc, ddof=1)),
                              ARI_mean=float(np.mean(ari)), ARI_min=float(min(ari)), mean_sd_P_per_indent=float(PP.std(0, ddof=1).mean()))
o["article"] = {"stored map-E ROC-AUC": round(o["stored"]["mapE_auc"], 3), "retraining exact": o["retrained_vs_stored"]["mapE_identical"],
                "other seeds": f'{o["forest_seeds_0_19"]["mapE_auc_mean"]:.3f} +/- {o["forest_seeds_0_19"]["mapE_auc_sd"]:.3f}',
                "ARI": round(o["forest_seeds_0_19"]["ARI_mean"], 2), "test accuracy (%)": round(100 * o["stored"]["test_accuracy"], 2)}
h.save("retrain_reproducibility", o)
