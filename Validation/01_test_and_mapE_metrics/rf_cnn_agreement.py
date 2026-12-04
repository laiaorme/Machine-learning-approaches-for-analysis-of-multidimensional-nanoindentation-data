"""Agreement between the PCA-Random Forest and the CNN WC probabilities on evaluation map E.

Computes, on the 624 registered indents of map E:
  - Pearson correlation of the two WC probabilities;
  - fraction of indents assigned to the same phase (WC when P(WC) >= 0.5) and Cohen's kappa;
  - same-phase fraction on the clear-phase (WC area fraction < 0.2 or > 0.8) and transition indents;
  - same-phase fraction when both probabilities lie further than 0.3 from one half, and when
    either lies within 0.2 of one half, with the share of such ambiguous indents per subset.

Inputs:  Data/Map-E_per_indent_SEM_registration.csv (RF_pWC, CNN_pWC, wc_fraction)
Outputs: Outputs/Validation/01_test_and_mapE_metrics/rf_cnn_agreement.json
Article: Section 4.3.2 and Figure 5f (r = 0.81, same phase 89%, kappa = 0.76, 98% / 73%, clear 92%, transition 86%).
Environment: exact RF stack (scikit-learn 1.5.0, NumPy 1.26.4); CPU only.
"""
import numpy as np
from sklearn.metrics import cohen_kappa_score

from _helpers import clear_mask, load_map_e, write_json

D = load_map_e()
rf, cnn = D.RF_pWC.values, D.CNN_pWC.values
clear = clear_mask(D.wc_fraction.values)
a, b = rf >= 0.5, cnn >= 0.5
same = a == b
both_confident = (np.abs(rf - 0.5) > 0.3) & (np.abs(cnn - 0.5) > 0.3)
either_ambiguous = (np.abs(rf - 0.5) < 0.2) | (np.abs(cnn - 0.5) < 0.2)

out = dict(
    n=int(len(rf)),
    pearson_r=float(np.corrcoef(rf, cnn)[0, 1]),
    same_phase=float(same.mean()), n_same_phase=int(same.sum()),
    cohen_kappa=float(cohen_kappa_score(a, b)),
    same_phase_clear=float(same[clear].mean()), same_phase_transition=float(same[~clear].mean()),
    same_phase_both_beyond_0p3=float(same[both_confident].mean()), n_both_beyond_0p3=int(both_confident.sum()),
    same_phase_either_within_0p2=float(same[either_ambiguous].mean()), n_either_within_0p2=int(either_ambiguous.sum()),
    share_either_within_0p2_clear=float(either_ambiguous[clear].mean()),
    share_either_within_0p2_transition=float(either_ambiguous[~clear].mean()),
)
path = write_json("rf_cnn_agreement.json", out)
print(f"r = {out['pearson_r']:.2f}; same phase {100 * out['same_phase']:.0f}% ({out['n_same_phase']}/{out['n']}); "
      f"kappa = {out['cohen_kappa']:.2f}")
print(f"clear {100 * out['same_phase_clear']:.0f}%, transition {100 * out['same_phase_transition']:.0f}%; "
      f"both beyond 0.3 {100 * out['same_phase_both_beyond_0p3']:.0f}% (n = {out['n_both_beyond_0p3']}); "
      f"either within 0.2 {100 * out['same_phase_either_within_0p2']:.0f}% (n = {out['n_either_within_0p2']})")
print("written", path.relative_to(path.parents[3]))
