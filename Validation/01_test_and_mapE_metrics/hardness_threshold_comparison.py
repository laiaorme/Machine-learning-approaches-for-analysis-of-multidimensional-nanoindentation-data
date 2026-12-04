"""Comparison of the curve-based phase assignments with the best threshold on the depth-averaged hardness (map E).

Computes, on the 624 registered indents of map E:
  - the depth-averaged hardness threshold of largest Youden index against the SEM phase
    (fitted on the same indents);
  - the fraction of indents on which the Random Forest (WC when P(WC) >= 0.5) and the CNN assign
    a different phase from that threshold, and, on the indents where the Random Forest departs
    from the threshold, the fraction on which the SEM phase agrees with the threshold;
  - Spearman correlation of each WC probability with the depth-averaged hardness, overall and
    within the WC and binder classes of the micrograph.

Inputs:  Data/Map-E_per_indent_SEM_registration.csv (H_GPa, RF_pWC, CNN_pWC, sem_phase_WC)
Outputs: Outputs/Validation/01_test_and_mapE_metrics/hardness_threshold_comparison.json
Article: Discussion (Section 5, about 13% of the evaluation indents); Supplementary Section 4
         (15.8 GPa; 13.1%; 73%; CNN 10.4%; Spearman 0.62, 0.76, 0.62/0.42 against 0.43/0.28).
Environment: exact RF stack (scikit-learn 1.5.0, NumPy 1.26.4); CPU only.
"""
import numpy as np
from scipy import stats
from sklearn.metrics import roc_curve

from _helpers import load_map_e, write_json

D = load_map_e()
y = D.sem_phase_WC.values.astype(int)
H = D.H_GPa.values
fpr, tpr, thr = roc_curve(y, H)
h_thr = float(thr[np.argmax(tpr - fpr)])
h_class = H >= h_thr

out = dict(n=int(len(y)), H_threshold_GPa=h_thr,
           threshold_agreement_with_SEM=float((h_class == y).mean()))
for k, col in (("RF", "RF_pWC"), ("CNN", "CNN_pWC")):
    p = D[col].values
    differs = (p >= 0.5) != h_class
    r = dict(n_differs=int(differs.sum()), frac_differs=float(differs.mean()),
             SEM_agrees_with_threshold_where_differs=float((h_class[differs] == y[differs]).mean()),
             n_ties_at_0p5=int((p == 0.5).sum()),
             spearman_vs_H=float(stats.spearmanr(p, H)[0]),
             spearman_vs_H_within_SEM_WC=float(stats.spearmanr(p[y == 1], H[y == 1])[0]),
             spearman_vs_H_within_SEM_binder=float(stats.spearmanr(p[y == 0], H[y == 0])[0]))
    out[k] = r

path = write_json("hardness_threshold_comparison.json", out)
print(f"Youden threshold on depth-averaged H: {h_thr:.1f} GPa")
for k in ("RF", "CNN"):
    r = out[k]
    print(f"{k:3s} differs from threshold on {100 * r['frac_differs']:.1f}% ({r['n_differs']}/{out['n']}); "
          f"SEM agrees with threshold on {100 * r['SEM_agrees_with_threshold_where_differs']:.0f}% of those; "
          f"Spearman vs H {r['spearman_vs_H']:.2f} (SEM WC {r['spearman_vs_H_within_SEM_WC']:.2f}, "
          f"binder {r['spearman_vs_H_within_SEM_binder']:.2f})")
print("written", path.relative_to(path.parents[3]))
