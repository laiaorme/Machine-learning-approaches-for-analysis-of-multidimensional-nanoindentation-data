"""Spatially blocked cross-validation of the PCA-Random Forest on the labelled curves.

The 25 grid rows of each labelled map (A to D) are cut into 3, 5 or 10 contiguous bands of
whole rows; each band is held out as a whole (GroupKFold), and every training curve of the
same map lying in a held-out row or in the row adjacent to a held-out band is removed from
the training set (guard row), so that no test indent is an immediate (4-connected) neighbour
of a training indent. A random 5-fold split (KFold, shuffled, seed 0) without guard is the
reference. Reported: mean and standard deviation (ddof = 1) of the ROC-AUC across folds,
mean number of training curves removed by the guard, and the fraction of test curves with a
training neighbour.
Inputs:  Data/Map-A..Map-D, Data/training_labels.xlsx
Output:  Outputs/Validation/03_rf_preprocessing_sensitivity/04_blocked_cv_guard_row.json
Supports: Supplementary Section 15 (ROC-AUC 0.980 +/- 0.015, 0.982 +/- 0.007 and
         0.981 +/- 0.018 for 3, 5 and 10 bands; random five-fold split 0.982 +/- 0.006);
         Methods Section 3.1 (Table 2 paragraph).
Environment: exact RF stack (scikit-learn 1.5.0, NumPy 1.26.4).
"""
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, KFold

import _helpers as h

XS, XH, L2, L = h.build()
y = L2.label.values
mp = L2["map"].values
row = np.array([h.grid(t)[0] for t in L2.t])
col = np.array([h.grid(t)[1] for t in L2.t])
NB4 = [(1, 0), (-1, 0), (0, 1), (0, -1)]


def frac_with_train_neighbour(train_idx, test_idx):
    s = {(mp[i], row[i], col[i]) for i in train_idx}
    return float(np.mean([any((mp[i], row[i] + dr, col[i] + dc) in s for dr, dc in NB4) for i in test_idx]))


o = dict(n=len(y), L=int(L))
for nb in (3, 5, 10):
    groups = np.array([f"{m}{min(r * nb // 25, nb - 1)}" for m, r in zip(mp, row)], dtype=object)
    aucs, dropped, neigh = [], [], []
    for a, b in GroupKFold(nb).split(XS, y, groups):
        held = set(zip(mp[b], row[b]))
        keep = np.array([not any((mp[i], row[i] + d) in held for d in (-1, 0, 1)) for i in a])
        a2 = a[keep]
        dropped.append(int((~keep).sum()))
        if y[b].min() == y[b].max():
            continue
        aucs.append(roc_auc_score(y[b], h.proba(h.fit(XS[a2], XH[a2], y[a2]), XS[b], XH[b])))
        neigh.append(frac_with_train_neighbour(a2, b))
    o[f"guard_{nb}_bands"] = dict(folds=len(aucs), auc_mean=float(np.mean(aucs)), auc_sd=float(np.std(aucs, ddof=1)),
                                  train_curves_removed_mean=float(np.mean(dropped)),
                                  frac_test_with_train_neighbour=float(np.mean(neigh)))

aucs, neigh = [], []
for a, b in KFold(5, shuffle=True, random_state=0).split(XS):
    aucs.append(roc_auc_score(y[b], h.proba(h.fit(XS[a], XH[a], y[a]), XS[b], XH[b])))
    neigh.append(frac_with_train_neighbour(a, b))
o["random_5_fold"] = dict(auc_mean=float(np.mean(aucs)), auc_sd=float(np.std(aucs, ddof=1)),
                          frac_test_with_train_neighbour=float(np.mean(neigh)))
h.save("04_blocked_cv_guard_row", o)
