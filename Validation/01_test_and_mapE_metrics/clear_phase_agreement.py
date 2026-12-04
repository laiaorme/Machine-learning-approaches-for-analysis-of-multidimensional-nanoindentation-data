"""Phase agreement with the registered SEM phase on the clear-phase indents of map E, and transition-subset ROC-AUC.

Computes, on map E:
  - ROC-AUC of the depth-averaged hardness, the Random Forest and the CNN on the transition
    indents (WC area fraction 0.2 to 0.8) with 95% bootstrap CIs;
  - raw and balanced phase agreement with the SEM phase on the clear-phase indents
    (WC area fraction < 0.2 or > 0.8) for k-means, GMM, skew-normal mixture, Random Forest
    and CNN (curve-based routes: WC when P(WC) >= 0.5);
  - paired comparison of the Random Forest and the CNN on the clear-phase indents: bootstrap
    CIs of each agreement and of their difference, and the exact McNemar test on the
    discordant indents.
Bootstrap: 5000 resamples, one numpy default_rng(23) stream drawn in a fixed order (for each
of hardness, Random Forest and CNN: clear-phase subset, then transition subset; then the paired
clear-phase agreement), resampling with Generator.choice.

Inputs:  Data/Map-E_per_indent_SEM_registration.csv
Outputs: Outputs/Validation/01_test_and_mapE_metrics/clear_phase_agreement.json
Article: Section 4.5 (clear-phase agreement RF 91%, CNN 94%); Discussion, Section 5 (k-means 93%; McNemar P = 0.17);
         Supplementary Section 6, Supplementary Table 1 (clear-phase and transition rows).
Environment: exact RF stack (scikit-learn 1.5.0, NumPy 1.26.4); CPU only.
"""
import numpy as np
from scipy import stats
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

from _helpers import clear_mask, load_map_e, write_json

N_BOOT = 5000
SEED = 23

D = load_map_e()
y = D.sem_phase_WC.values.astype(int)
clear = clear_mask(D.wc_fraction.values)
trans = ~clear
rng = np.random.default_rng(SEED)
scores = {"H": D.H_GPa.values, "RF": D.RF_pWC.values, "CNN": D.CNN_pWC.values}


def subset_ci(score, idx):
    v = []
    for _ in range(N_BOOT):
        i = rng.choice(idx, len(idx))
        if y[i].min() != y[i].max():
            v.append(roc_auc_score(y[i], score[i]))
    return [float(x) for x in np.percentile(v, [2.5, 97.5])]


out = dict(n=int(len(y)), n_clear=int(clear.sum()), n_transition=int(trans.sum()),
           clear_WC=int(y[clear].sum()), clear_binder=int((1 - y[clear]).sum()), transition_auc={})
for k, s in scores.items():
    subset_ci(s, np.where(clear)[0])  # keeps the order of the stream; clear-phase AUC CIs: mapE_auc_delong.py
    out["transition_auc"][k] = dict(auc=float(roc_auc_score(y[trans], s[trans])),
                                    ci95=subset_ci(s, np.where(trans)[0]))

classes = dict(kmeans=D.kmeans_class.values, gmm=D.gmm_class.values, skewnorm=D.skewnorm_class.values,
               RF=(D.RF_pWC.values >= 0.5).astype(int), CNN=(D.CNN_pWC.values >= 0.5).astype(int))
out["clear_agreement"] = {k: dict(raw=float((v[clear] == y[clear]).mean()),
                                  balanced=float(balanced_accuracy_score(y[clear], v[clear])))
                          for k, v in classes.items()}

idx = np.where(clear)[0]
ok_rf, ok_cnn = classes["RF"] == y, classes["CNN"] == y
acc = np.array([[ok_rf[i].mean(), ok_cnn[i].mean()] for i in (rng.choice(idx, len(idx)) for _ in range(N_BOOT))])
rf_only = int((ok_rf[idx] & ~ok_cnn[idx]).sum())
cnn_only = int((~ok_rf[idx] & ok_cnn[idx]).sum())
out["paired_clear_RF_CNN"] = dict(
    RF=float(ok_rf[idx].mean()), RF_ci95=[float(x) for x in np.percentile(acc[:, 0], [2.5, 97.5])],
    CNN=float(ok_cnn[idx].mean()), CNN_ci95=[float(x) for x in np.percentile(acc[:, 1], [2.5, 97.5])],
    CNN_minus_RF=float(ok_cnn[idx].mean() - ok_rf[idx].mean()),
    CNN_minus_RF_ci95=[float(x) for x in np.percentile(acc[:, 1] - acc[:, 0], [2.5, 97.5])],
    RF_only_correct=rf_only, CNN_only_correct=cnn_only,
    mcnemar_exact_P=float(stats.binomtest(min(rf_only, cnn_only), rf_only + cnn_only, 0.5).pvalue))

path = write_json("clear_phase_agreement.json", out)
print(f"clear-phase indents {out['n_clear']} ({out['clear_WC']} WC, {out['clear_binder']} binder); transition {out['n_transition']}")
for k, v in out["transition_auc"].items():
    print(f"transition AUC {k:4s} {v['auc']:.3f} [{v['ci95'][0]:.3f}, {v['ci95'][1]:.3f}]")
for k, v in out["clear_agreement"].items():
    print(f"clear agreement {k:9s} {100 * v['raw']:.1f}% (balanced {100 * v['balanced']:.1f}%)")
p = out["paired_clear_RF_CNN"]
print(f"RF {100 * p['RF']:.1f}% [{100 * p['RF_ci95'][0]:.1f}, {100 * p['RF_ci95'][1]:.1f}]; "
      f"CNN {100 * p['CNN']:.1f}% [{100 * p['CNN_ci95'][0]:.1f}, {100 * p['CNN_ci95'][1]:.1f}]; "
      f"CNN - RF {100 * p['CNN_minus_RF']:.1f} points [{100 * p['CNN_minus_RF_ci95'][0]:.1f}, {100 * p['CNN_minus_RF_ci95'][1]:.1f}]; "
      f"McNemar P = {p['mcnemar_exact_P']:.2f} ({p['CNN_only_correct']} against {p['RF_only_correct']})")
print("written", path.relative_to(path.parents[3]))
