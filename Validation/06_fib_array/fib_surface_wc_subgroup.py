"""Depth response of the FIB-sectioned indents with a WC surface against the WC fraction beneath them.

Uses the per-indent depth-band table (built from the FIB sections by fib_section_depth_bands.py) and computes,
within the indents with surface WC area fraction >= 0.75 (n = 12):
  - Spearman rho of the ratio H_dp/H_sh with the WC fraction 0.25-1.0 um below the impression (+-0.5 um),
    with the surface fraction and with the sub-surface fraction of the Index sheet;
  - two groups by the depth of the first WC-to-binder change along the impression axis (< 0.6 um: binder
    near; >= 1.0 um or none within 2 um, set to 2 um: WC deep): medians and ranges of the ratio, two-sided
    Mann-Whitney U test, median shallow hardness;
  - sensitivity of rho(ratio, WC fraction beneath) to surface cut-offs 0.70, 0.75, 0.80, half-widths
    0.3, 0.5, 0.7 um and the depth bands 0.25-0.5, 0.5-1.0, 0.25-1.0, 0-1.0 um;
  - Supplementary Table 8 (rounded).

Inputs : Data/FIB_array_5x5/per_indent_WC_fraction_by_depth_band.csv
Outputs: Outputs/Validation/06_fib_array/fib_surface_wc_subgroup.json
         Outputs/Validation/06_fib_array/supplementary_table8.csv
Article: Supplementary Section 13 (second paragraph), Supplementary Table 8; Discussion.
Environment: exact RF stack (pandas/SciPy only).
"""
import json

import pandas as pd
from scipy import stats

from _helpers import DEPTH_BAND_CSV, OUT, spearman

T = pd.read_csv(DEPTH_BAND_CSV, index_col=0)
T.index.name = "indent"
S = T[T.surface_wc_frac >= 0.75].copy()
S["z"] = S.first_change_um.fillna(2.0)
near, deep = S[S.z < 0.6], S[S.z >= 1.0]

res = {"n_subgroup": int(len(S)), "indents": [int(i) for i in S.index],
       "rho_ratio_vs_wc_0.25-1.0um_hw0.5": spearman(S.ratio_dp_sh, S["wc_0.25-1.0_hw0.5"]),
       "rho_ratio_vs_surface": spearman(S.ratio_dp_sh, S.surface_wc_frac),
       "rho_ratio_vs_subsurface_index": spearman(S.ratio_dp_sh, S.subsurface_wc_frac)}
for name, g in (("binder_within_0.6um", near), ("WC_to_1um_or_more", deep)):
    res[name] = {"n": int(len(g)), "indents": [int(i) for i in g.index],
                 "first_change_um_range": [float(g.first_change_um.min()), float(g.first_change_um.max())],
                 "n_no_change_within_2um": int(g.first_change_um.isna().sum()),
                 "ratio_median": round(float(g.ratio_dp_sh.median()), 3),
                 "ratio_range": [float(g.ratio_dp_sh.min()), float(g.ratio_dp_sh.max())],
                 "H_sh_median_GPa": round(float(g.H_sh.median()), 2)}
res["mannwhitney_p_two_sided"] = round(float(stats.mannwhitneyu(near.ratio_dp_sh, deep.ratio_dp_sh).pvalue), 4)

sens = {}
for cut in (0.70, 0.75, 0.80):
    G = T[T.surface_wc_frac >= cut]
    for hw in (0.3, 0.5, 0.7):
        for b in ("0.25-0.5", "0.5-1.0", "0.25-1.0", "0.0-1.0"):
            sens[f"cut{cut:.2f}|n={len(G)}|hw{hw}|{b}"] = spearman(G.ratio_dp_sh, G[f"wc_{b}_hw{hw}"])
    sens[f"cut{cut:.2f}|n={len(G)}|subsurface_index"] = spearman(G.ratio_dp_sh, G.subsurface_wc_frac)
    sens[f"cut{cut:.2f}|n={len(G)}|surface"] = spearman(G.ratio_dp_sh, G.surface_wc_frac)
res["sensitivity"] = sens
main = [v for k, v in sens.items() if k[:7] in ("cut0.70", "cut0.75") and "surface" not in k
        and not k.endswith("hw0.3|0.25-0.5")]
c80 = [v for k, v in sens.items() if k.startswith("cut0.80") and "surface" not in k]
res["sensitivity_summary"] = {
    "cut0.70_0.75_rho_range_excluding_hw0.3_band0.25-0.5": [min(v[0] for v in main), max(v[0] for v in main)],
    "cut0.70_0.75_max_P_same": max(v[1] for v in main),
    "hw0.3_band0.25-0.5_cut0.70_0.75": [sens[k] for k in sens if k.endswith("hw0.3|0.25-0.5") and k[:7] != "cut0.80"],
    "cut0.80_rho_range": [min(v[0] for v in c80), max(v[0] for v in c80)],
    "surface_min_P": min(v[1] for k, v in sens.items() if k.endswith("|surface"))}

def rnd(col, nd):
    """Round half to even on the stored binary value (Python round), as in Supplementary Table 8."""
    return col.map(lambda v: round(float(v), nd))


tab = pd.DataFrame({"Surface WC fraction": rnd(S.surface_wc_frac, 2),
                    "WC fraction 0.25-1.0 um below": rnd(S["wc_0.25-1.0_hw0.5"], 2),
                    "H at 20-50 nm (GPa)": rnd(S.H_sh, 1), "H at 100-140 nm (GPa)": rnd(S.H_dp, 1),
                    "Ratio": rnd(S.ratio_dp_sh, 2),
                    "First change to binder (um)": [("> 2" if pd.isna(v) else f"{round(float(v), 2):.2f}")
                                                    for v in S.first_change_um]})
OUT.mkdir(parents=True, exist_ok=True)
tab.to_csv(OUT / "supplementary_table8.csv")
json.dump(res, open(OUT / "fib_surface_wc_subgroup.json", "w"), indent=1)
print(json.dumps({k: v for k, v in res.items() if k != "sensitivity"}, indent=1))
print(tab.to_string())
