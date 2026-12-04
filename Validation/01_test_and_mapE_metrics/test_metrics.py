"""Held-out test metrics of the stored PCA-Random Forest and the stored CNN, with 95% bootstrap CIs.

Computes, for each model on its 216-curve labelled test partition:
  accuracy, balanced accuracy, F1 (WC), ROC-AUC, Brier score, confusion matrix and the expected
  calibration error over ten equal-width probability bins, with 95% percentile bootstrap CIs
  (5000 resamples of the test curves, numpy default_rng(0), resamples holding one class skipped).
Random Forest: P(WC) is rebuilt from test_results.xlsx (confidence = max class probability of the
  stored forest) and the class is the one returned by the forest (a tie at 0.5 goes to binder).
CNN: P(WC) is the uncalibrated softmax output of the stored network (deterministic pass);
  WC when P(WC) >= 0.5.

Inputs:  Outputs/RF/test_set_results/test_results.xlsx,
         Outputs/CNN/test_set_results/test216_predictions_calibration.csv (columns label, P_Uncalibrated)
Outputs: Outputs/Validation/01_test_and_mapE_metrics/test_metrics.json
Article: Section 4.3 and Table 3 (93.98% and 96.30%); Supplementary Section 6, Supplementary Table 1
         (labelled test partitions); expected calibration error over ten bins: 0.094 for the forest
         (Supplementary Section 10) and 0.033 for the network (Supplementary Section 3).
Environment: exact RF stack (scikit-learn 1.5.0, NumPy 1.26.4); CPU only.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, brier_score_loss, confusion_matrix,
                             f1_score, roc_auc_score)

from _helpers import ROOT, bootstrap, ci95, write_json

N_BOOT = 5000
SEED = 0
METRICS = ["accuracy", "balanced_accuracy", "f1_WC", "roc_auc", "brier"]


def ece_10(p, y):
    """Expected calibration error over ten equal-width bins of P(WC)."""
    b = np.clip((p * 10).astype(int), 0, 9)
    return float(sum((b == k).mean() * abs(p[b == k].mean() - y[b == k].mean()) for k in range(10) if (b == k).any()))


def evaluate(y, p, pred):
    def point(i):
        return [accuracy_score(y[i], pred[i]), balanced_accuracy_score(y[i], pred[i]), f1_score(y[i], pred[i]),
                roc_auc_score(y[i], p[i]), brier_score_loss(y[i], p[i])]

    allidx = np.arange(len(y))
    boot = bootstrap(lambda i: None if y[i].min() == y[i].max() else point(i), len(y), N_BOOT, SEED)
    r = {m: dict(value=float(v), ci95=ci95(boot[:, j])) for j, (m, v) in enumerate(zip(METRICS, point(allidx)))}
    r.update(n=int(len(y)), n_WC=int(y.sum()), n_correct=int((pred == y).sum()),
             confusion_matrix=confusion_matrix(y, pred).tolist(), ece_10_bins=ece_10(p, y))
    return r


T = pd.read_excel(ROOT / "Outputs" / "RF" / "test_set_results" / "test_results.xlsx")
y_rf = T.true_label.values.astype(int)
pred_rf = T.predicted_label.values.astype(int)
p_rf = np.where(pred_rf == 1, T.confidence.values, 1 - T.confidence.values)

C = pd.read_csv(ROOT / "Outputs" / "CNN" / "test_set_results" / "test216_predictions_calibration.csv")
y_cnn = C.label.values.astype(int)
p_cnn = C.P_Uncalibrated.values
pred_cnn = (p_cnn >= 0.5).astype(int)

out = dict(n_boot=N_BOOT, bootstrap_seed=SEED, RF=evaluate(y_rf, p_rf, pred_rf), CNN=evaluate(y_cnn, p_cnn, pred_cnn))
path = write_json("test_metrics.json", out)
for k in ("RF", "CNN"):
    r = out[k]
    a, b, f, u, s = (r[m] for m in METRICS)
    print(f"{k}: {r['n_correct']}/{r['n']} accuracy {100 * a['value']:.2f}% [{100 * a['ci95'][0]:.1f}, {100 * a['ci95'][1]:.1f}]; "
          f"balanced {100 * b['value']:.2f}% [{100 * b['ci95'][0]:.1f}, {100 * b['ci95'][1]:.1f}]; "
          f"F1 {f['value']:.3f} [{f['ci95'][0]:.3f}, {f['ci95'][1]:.3f}]; AUC {u['value']:.3f} [{u['ci95'][0]:.3f}, {u['ci95'][1]:.3f}]; "
          f"Brier {s['value']:.3f} [{s['ci95'][0]:.3f}, {s['ci95'][1]:.3f}]; ECE (10 bins) {r['ece_10_bins']:.3f}")
print("written", path.relative_to(path.parents[3]))
