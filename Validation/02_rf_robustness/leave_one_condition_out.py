"""Leave-one-condition-out and leave-one-map-out validation of the PCA-Random Forest, and the
acquisition-condition signature of the curve features, for two depth windows.

For the reference 20 to 100 nm window and a common 20 to 80 nm window:
  - reference split (seed 42): test ROC-AUC and map-E ROC-AUC against the registered SEM phase,
    2000 bootstrap resamples;
  - leave-one-map-out (maps A to D): ROC-AUC with 2000-resample interval, accuracy at P(WC) >= 0.5,
    binder recall for the binder-only maps B and D;
  - leave-one-condition-out: condition A/B (1 um grid, 10 nm/s) and condition C/D (2 um grid, 100 nm/s),
    each held out in turn;
  - condition signature: within each class, a Random Forest on the 20 PCA scores predicts the
    acquisition condition under stratified 5-fold cross-validation (seed 0); also with the PCA
    fitted inside each fold.

Inputs: Data/Map-A..E, Data/training_labels.xlsx, Data/Map-E_per_indent_SEM_registration.csv.
Output: Outputs/Validation/02_rf_robustness/leave_one_condition_out.json
Article: Supplementary Section 7 and Supplementary Table 2 (C/D -> A/B 0.98, 95.6%; A/B -> C/D 0.93,
         76.6%; signature 0.997 to 0.998; 20 to 80 nm window map-E ROC-AUC 0.730 against 0.784).
Environment: exact RF stack (scikit-learn 1.5.0, NumPy 1.26.4).
"""
import numpy as np
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

import _helpers as h

h.preload()
E = h.map_e(); ys = E.sem_phase_WC.values.astype(int); T = E.index.values
o = dict(env=h.env())


def scores(yy, p, seed):
    d = dict(n=len(yy), n_WC=int(yy.sum()), accuracy=accuracy_score(yy, p >= 0.5))
    if yy.min() == yy.max():
        d["binder_recall"] = float((p < 0.5).mean())
        return d
    d.update(auc=roc_auc_score(yy, p), auc_ci=h.boot_auc_ci(yy, p, 2000, seed), balanced_accuracy=balanced_accuracy_score(yy, p >= 0.5),
             recall_WC=float((p[yy == 1] >= 0.5).mean()), recall_binder=float((p[yy == 0] < 0.5).mean()))
    return d


for lo, hi in [(20.0, 100.0), (20.0, 80.0)]:
    XS, XH, lab, L = h.build(lo, hi); y = lab.label.values; mp = lab["map"].values
    r = dict(L=int(L), n=len(y))
    tr, te = h.split(y); m0 = h.fit(XS[tr], XH[tr], y[tr])
    XSE, XHE, TE = h.map_matrix("E", L, lo, hi); assert np.array_equal(TE, T)
    pt, pE = h.proba(m0, XS[te], XH[te]), h.proba(m0, XSE, XHE)
    r["reference_split"] = dict(test_auc=roc_auc_score(y[te], pt), test_auc_ci=h.boot_auc_ci(y[te], pt, 2000, 3),
                                mapE_auc=roc_auc_score(ys, pE), mapE_auc_ci=h.boot_auc_ci(ys, pE, 2000, 3))
    r["leave_one_map_out"] = {}
    for m in "ABCD":
        a, b = mp != m, mp == m
        r["leave_one_map_out"][m] = scores(y[b], h.proba(h.fit(XS[a], XH[a], y[a]), XS[b], XH[b]), 5)
    cond = np.where(np.isin(mp, ["A", "B"]), 1, 2)
    r["leave_one_condition_out"] = {}
    for c, nm in [(1, "train_CD_test_AB"), (2, "train_AB_test_CD")]:
        a, b = cond != c, cond == c
        r["leave_one_condition_out"][nm] = dict(n_train=int(a.sum()), **scores(y[b], h.proba(h.fit(XS[a], XH[a], y[a]), XS[b], XH[b]), 5))
    sig = {}
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    for cls, nm in [(0, "binder"), (1, "WC")]:
        k = y == cls; ck = cond[k]
        Z = np.hstack([PCA(10, random_state=h.SEED).fit_transform(XS[k]), PCA(10, random_state=h.SEED).fit_transform(XH[k])])
        pp = cross_val_predict(h.rf(), Z, ck, cv=cv, method="predict_proba")[:, 1]
        fold = []
        for a, b in cv.split(XS[k], ck):
            mm = h.fit(XS[k][a], XH[k][a], (ck[a] == 2).astype(int))
            fold.append(roc_auc_score(ck[b] == 2, h.proba(mm, XS[k][b], XH[k][b])))
        sig[nm] = dict(n=int(k.sum()), auc=roc_auc_score(ck == 2, pp), auc_pca_in_fold_mean=float(np.mean(fold)))
    r["condition_signature"] = sig
    o[f"{int(lo)}-{int(hi)}nm"] = r


def row(d):
    return f'{d["auc"]:.3f} [{d["auc_ci"][0]:.3f}, {d["auc_ci"][1]:.3f}]; {100 * d["accuracy"]:.1f}%' if "auc" in d else f'binder recall {100 * d["binder_recall"]:.1f}%'


o["supplementary_table_2"] = {w: {"Condition A/B (trained on C/D)": row(o[w]["leave_one_condition_out"]["train_CD_test_AB"]),
                                  "Condition C/D (trained on A/B)": row(o[w]["leave_one_condition_out"]["train_AB_test_CD"]),
                                  **{f"Map {m}": row(o[w]["leave_one_map_out"][m]) for m in "ABCD"},
                                  "Condition signature": f'{o[w]["condition_signature"]["binder"]["auc"]:.3f} (binder), {o[w]["condition_signature"]["WC"]["auc"]:.3f} (WC)',
                                  "Map E vs SEM": f'{o[w]["reference_split"]["mapE_auc"]:.3f} [{o[w]["reference_split"]["mapE_auc_ci"][0]:.3f}, {o[w]["reference_split"]["mapE_auc_ci"][1]:.3f}]'}
                              for w in ["20-100nm", "20-80nm"]}
h.save("leave_one_condition_out", o)
