"""WC probability of the hardest curves of the evaluation map and its relation to softening.

For the 624 indents of map E: H100 is the median hardness between 95 and 105 nm contact
depth and the softening ratio is the mean hardness at 90 to 100 nm divided by that at 20 to
30 nm (raw curves). For the 15 indents with the highest H100, the WC probability of the
deposited forest (RF_pWC), of the network (CNN_pWC) and of a forest retrained on the same
training partition without per-curve normalisation (smoothed curves, absolute scale) is
summarised. The softening ratio of the 15 hardest indents is compared with that of the
confidently classified indents (RF_pWC > 0.9), and the Spearman correlation between the WC
probability and the ratio is computed over the indents with H100 > 20 GPa.
Inputs:  Data/Map-A..Map-E, Data/training_labels.xlsx, Data/Map-E_per_indent_SEM_registration.csv
         (columns RF_pWC, CNN_pWC, sem_phase_WC)
Output:  Outputs/Validation/03_rf_preprocessing_sensitivity/07_hardest_curves.json
Supports: Discussion, Section 5 (Figure 8d paragraph: Random Forest 0.45 to 0.88 for the 15
         hardest indents, all WC in the micrograph; network 0.90 to 1.00; Random Forest trained
         without normalisation 0.94 to 1.00); Supplementary Section 4 (softening ratio 0.74
         against 0.58; forest without normalisation: ROC-AUC 0.89 on map E
         and 100% accuracy on the test partition).
Environment: exact RF stack (scikit-learn 1.5.0, NumPy 1.26.4).
"""
import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score

import _helpers as h

D = h.map_e_table()
H100, ratio = [], []
for t in D.test:
    _, H, _ = h.curve("E", t, 95, 105)
    H100.append(np.median(H) if len(H) else np.nan)
    hc, H, _ = h.curve("E", t, 20, 100)
    ok = (hc < 30).any() and (hc > 90).any()
    ratio.append(H[hc > 90].mean() / H[hc < 30].mean() if ok else np.nan)
D["H100"], D["ratio"] = H100, ratio

# forest without per-curve normalisation, same partition and settings
XS, XH, L2, L = h.build(normalise=False)
y = L2.label.values
tr, te = h.split(L2)
m_raw = h.fit(XS[tr], XH[tr], y[tr])
XSE, XHE, TE = h.map_matrix("E", L, normalise=False)
assert np.array_equal(TE, D.test.values)
D["RF_unnormalised"] = h.proba(m_raw, XSE, XHE)

top = D.nlargest(15, "H100")
conf = D[D.RF_pWC > 0.9]
hard = D[D.H100 > 20]


def summary(v):
    return dict(min=float(v.min()), max=float(v.max()), median=float(v.median()), mean=float(v.mean()))


def rho(col):
    r = stats.spearmanr(hard[col], hard.ratio, nan_policy="omit")
    return dict(rho=float(r[0]), P=float(r[1]))


h.save("07_hardest_curves", dict(
    n=len(D), top15_tests=[int(t) for t in top.test], top15_frac_sem_WC=float(top.sem_phase_WC.mean()),
    top15_RF=summary(top.RF_pWC), top15_CNN=summary(top.CNN_pWC), top15_RF_unnormalised=summary(top.RF_unnormalised),
    top15_ratio_median=float(top.ratio.median()), n_confident=len(conf), confident_ratio_median=float(conf.ratio.median()),
    n_H100_gt_20=len(hard), spearman_ratio_RF=rho("RF_pWC"), spearman_ratio_CNN=rho("CNN_pWC"),
    spearman_ratio_RF_unnormalised=rho("RF_unnormalised"),
    unnormalised_test_accuracy=float(((h.proba(m_raw, XS[te], XH[te]) >= 0.5) == y[te]).mean()),
    unnormalised_mapE_auc=float(roc_auc_score(D.sem_phase_WC.astype(int), D.RF_unnormalised))))
