"""ROC-AUC against the registered SEM phase on evaluation map E, with bootstrap CIs and paired DeLong tests.

Computes, on the 624 registered indents of map E (sem_phase_WC = 1 for WC):
  - ROC-AUC of the depth-averaged hardness, the depth-averaged modulus, an out-of-fold
    logistic regression on (H, E) (stratified 5-fold, shuffle, random_state 0),
    the PCA-Random Forest probability and the CNN probability;
  - 95% percentile bootstrap CIs (5000 resamples of the indents);
  - paired DeLong tests (midranks) and bootstrap CIs of the paired differences
    hardness - RF, hardness - CNN, RF - CNN, hardness - logistic;
  - ROC-AUC with bootstrap CIs on the clear-phase indents (WC area fraction < 0.2 or > 0.8).
Bootstrap seeds (numpy default_rng): 20261030 for the scalar scores, the Random Forest and
their differences; 0 for the CNN and the differences that involve it; for the clear-phase
subset 1 for hardness and Random Forest and 0 for the CNN. Each seed starts a fresh stream.

Inputs:  Data/Map-E_per_indent_SEM_registration.csv (H_GPa, E_GPa, RF_pWC, CNN_pWC, wc_fraction, sem_phase_WC)
Outputs: Outputs/Validation/01_test_and_mapE_metrics/mapE_auc_delong.json
Article: Section 4.5 and Table 3 (ROC-AUC 0.92 / 0.78 / 0.82); Supplementary Section 6,
         Supplementary Table 1 (evaluation map, paired differences, clear-phase ROC-AUC).
Environment: exact RF stack (scikit-learn 1.5.0, NumPy 1.26.4); CPU only.
"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from _helpers import bootstrap, ci95, clear_mask, delong, load_map_e, write_json

N_BOOT = 5000
SEED_SCALAR_RF = 20261030
SEED_CNN = 0
SEED_CLEAR_H_RF = 1
SEED_CLEAR_CNN = 0

D = load_map_e()
y = D.sem_phase_WC.values.astype(int)
X = np.c_[D.H_GPa.values, D.E_GPa.values]
logistic_oof = cross_val_predict(
    LogisticRegression(max_iter=1000), (X - X.mean(0)) / X.std(0), y,
    cv=StratifiedKFold(5, shuffle=True, random_state=0), method="predict_proba")[:, 1]
scores = {"H": D.H_GPa.values, "E": D.E_GPa.values, "logistic_HE_oof": logistic_oof,
          "RF": D.RF_pWC.values, "CNN": D.CNN_pWC.values}
names = list(scores)
n = len(y)


def auc_all(idx):
    if y[idx].min() == y[idx].max():
        return None
    return [roc_auc_score(y[idx], scores[k][idx]) for k in names]


boot = {SEED_SCALAR_RF: bootstrap(auc_all, n, N_BOOT, SEED_SCALAR_RF),
        SEED_CNN: bootstrap(auc_all, n, N_BOOT, SEED_CNN)}
col = {k: i for i, k in enumerate(names)}


def seed_for(*keys):
    return SEED_CNN if "CNN" in keys else SEED_SCALAR_RF


out = dict(n=int(n), n_WC=int(y.sum()), n_boot=N_BOOT, auc={}, paired={}, clear_phase={})
for k in names:
    b = boot[seed_for(k)]
    out["auc"][k] = dict(auc=float(roc_auc_score(y, scores[k])), ci95=ci95(b[:, col[k]]), bootstrap_seed=seed_for(k))

for a, c in [("H", "RF"), ("H", "CNN"), ("RF", "CNN"), ("H", "logistic_HE_oof")]:
    _, _, d, z, p = delong(y, scores[a], scores[c])
    b = boot[seed_for(a, c)]
    out["paired"][f"{a} - {c}"] = dict(diff=d, delong_z=z, delong_P=p, ci95=ci95(b[:, col[a]] - b[:, col[c]]),
                                       bootstrap_seed=seed_for(a, c))

clear = clear_mask(D.wc_fraction.values)
yc = y[clear]
out["clear_phase"] = dict(n=int(clear.sum()), n_WC=int(yc.sum()), n_binder=int((1 - yc).sum()))
for k, seed in [("H", SEED_CLEAR_H_RF), ("RF", SEED_CLEAR_H_RF), ("CNN", SEED_CLEAR_CNN)]:
    sc = scores[k][clear]
    b = bootstrap(lambda i: None if yc[i].min() == yc[i].max() else roc_auc_score(yc[i], sc[i]),
                  len(yc), N_BOOT, seed)
    out["clear_phase"][k] = dict(auc=float(roc_auc_score(yc, sc)), ci95=ci95(b), bootstrap_seed=seed)

path = write_json("mapE_auc_delong.json", out)
for k, v in out["auc"].items():
    print(f"AUC {k:16s} {v['auc']:.3f} [{v['ci95'][0]:.3f}, {v['ci95'][1]:.3f}]")
for k, v in out["paired"].items():
    print(f"{k:22s} {v['diff']:+.3f} [{v['ci95'][0]:.3f}, {v['ci95'][1]:.3f}]  P = {v['delong_P']:.2g}")
for k in ("H", "RF", "CNN"):
    v = out["clear_phase"][k]
    print(f"clear-phase AUC {k:4s} {v['auc']:.3f} [{v['ci95'][0]:.3f}, {v['ci95'][1]:.3f}]")
print("written", path.relative_to(path.parents[3]))
