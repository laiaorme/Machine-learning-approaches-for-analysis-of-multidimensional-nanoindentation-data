"""Hardness of the 20 FIB-sectioned indents against their surface and sub-surface WC area fractions.

Computes, for the 20 sectioned indents of the 5 x 5 KLA iNano array:
  - Spearman correlations of H_sh (20-50 nm), H_dp (100-140 nm) and H_dp/H_sh with the surface WC area
    fraction, the sub-surface WC area fraction and their difference (sub-surface minus surface);
  - bootstrap 95% intervals (5000 resamples of indents, seed 0) of rho(H, sub-surface) - rho(H, surface)
    for H_sh and H_dp;
  - the number of indents whose majority phase (WC fraction >= 0.5) differs between surface and section.

Inputs : Data/FIB_array_5x5/KLA_iNano_WC20Co_5x5_FIB-sectioned_indents.xlsx (Index, Test N sheets)
Outputs: Outputs/Validation/06_fib_array/fib_hardness_wc_correlations.json
         Outputs/Validation/06_fib_array/fib_hardness_wc_per_indent.csv
Article: Supplementary Section 13 (first paragraph), Supplementary Table 7 (rows 1 to 3).
Environment: exact RF stack (no model is used; any recent NumPy/SciPy/pandas gives the same numbers).
"""
import json

import numpy as np
from scipy import stats

from _helpers import OUT, load_index, spearman, window_hardness

OUT.mkdir(parents=True, exist_ok=True)
ix = load_index()
T = window_hardness(ix.index).join(ix[["surface_wc_frac", "subsurface_wc_frac"]])
T["ratio_dp_sh"] = T.H_dp / T.H_sh
T["delta_sub_minus_surf"] = T.subsurface_wc_frac - T.surface_wc_frac
T.index.name = "indent"

res = {"n": int(len(T)), "table7": {}}
for v in ("H_sh", "H_dp", "ratio_dp_sh"):
    res["table7"][v] = {f: spearman(T[v], T[c]) for f, c in
                        (("surface", "surface_wc_frac"), ("subsurface", "subsurface_wc_frac"),
                         ("sub_minus_surface", "delta_sub_minus_surf"))}

# bootstrap of the difference between the sub-surface and surface correlations (H_sh first, then H_dp)
rng = np.random.default_rng(0)
a, b = T.surface_wc_frac.to_numpy(), T.subsurface_wc_frac.to_numpy()
res["bootstrap_rho_sub_minus_surf_[median,2.5%,97.5%]"] = {}
for v in ("H_sh", "H_dp"):
    x, d = T[v].to_numpy(), []
    for _ in range(5000):
        j = rng.integers(0, len(x), len(x))
        d.append(stats.spearmanr(x[j], b[j])[0] - stats.spearmanr(x[j], a[j])[0])
    res["bootstrap_rho_sub_minus_surf_[median,2.5%,97.5%]"][v] = [
        round(float(np.nanmedian(d)), 3), round(float(np.nanpercentile(d, 2.5)), 3),
        round(float(np.nanpercentile(d, 97.5)), 3)]

change = (T.surface_wc_frac >= 0.5) != (T.subsurface_wc_frac >= 0.5)
res["majority_phase_change"] = {"n": int(change.sum()), "indents": [int(i) for i in T.index[change]]}

json.dump(res, open(OUT / "fib_hardness_wc_correlations.json", "w"), indent=1)
T.round(4).to_csv(OUT / "fib_hardness_wc_per_indent.csv")
print(json.dumps(res, indent=1))
