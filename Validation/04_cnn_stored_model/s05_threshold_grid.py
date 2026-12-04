"""Sensitivity of the CNN uncertainty filter to its two thresholds (map E).

For entropy thresholds 0.05 to 0.7 and mutual-information thresholds 1e-5 to 0.1 (and no MI
limit, coded 9.0), computes the retained fraction of the 624 indents and the agreement with the
registered SEM phase on the retained clear-phase indents, for the seed-0 run of 35 Monte Carlo
dropout passes and as mean and standard deviation over seeds 0 to 49.

Inputs:  Outputs/Validation/04_cnn_stored_model/cache/mc_seeds.npz (s03),
         Data/Map-E_per_indent_SEM_registration.csv, Outputs/CNN/map_E_predictions/threshold_grid.csv
Outputs: Outputs/Validation/04_cnn_stored_model/threshold_grid.csv,
         Outputs/Validation/04_cnn_stored_model/s05_threshold_grid.json
Article: Supplementary Section 10 and Supplementary Table 6 (52/57/62/68/75% retained for MI 0.0005 to 0.01;
         94.7 to 95.7% clear-phase agreement; 92.9% at 1e-4 and 89.8% at 1e-5; entropy threshold without effect
         from 0.1 to 0.6 at MI 0.001).
Environment: CNN stack (CPU only).
"""
import json

import numpy as np
import pandas as pd

from _helpers import CACHE, CNN_OUT, OUT, sem_table

e = np.load(CACHE / "mc_seeds.npz")
F = sem_table(e["tests"])
y, clear = F.sem_phase_WC.values.astype(int), F.clear.values
ENT = [0.05, 0.1, 0.2, 0.3, 0.325, 0.4, 0.5, 0.6, 0.7]
MIS = [1e-5, 1e-4, 2e-4, 5e-4, 1e-3, 2e-3, 5e-3, 1e-2, 2e-2, 5e-2, 1e-1, 9.0]


def agree(p, mask):
    c = clear & mask
    return mask.mean(), (((p >= .5).astype(int))[c] == y[c]).mean() if c.sum() else np.nan


rows = []
for ent in ENT:
    for mt in MIS:
        k = lambda s: (e["H_mean"][s] < ent) & (e["mean_H"][s] < ent) & (e["MI"][s] < mt)
        a0 = agree(e["p1"][0], k(0))
        fr = np.array([agree(e["p1"][s], k(s)) for s in range(e["p1"].shape[0])])
        rows.append(dict(entropy=ent, MI=mt, ret_seed0=a0[0], clear_seed0=a0[1], ret_mean=fr[:, 0].mean(), ret_sd=fr[:, 0].std(ddof=1),
                         clear_mean=np.nanmean(fr[:, 1]), clear_sd=np.nanstd(fr[:, 1], ddof=1)))
G = pd.DataFrame(rows)
G.to_csv(OUT / "threshold_grid.csv", index=False)

dep = pd.read_csv(CNN_OUT / "map_E_predictions" / "threshold_grid.csv")
num = ["ret_seed0", "clear_seed0", "ret_mean", "ret_sd", "clear_mean", "clear_sd"]
row = lambda ent, mt: G[(G.entropy == ent) & (np.isclose(G.MI, mt))].iloc[0]
o = dict(max_abs_diff_vs_deposited={c: float(np.nanmax(np.abs(G[c].values - dep[c].values))) for c in num},
         table6_seed0={f"entropy {ent}": {f"MI<{mt:g}": [round(100 * row(ent, mt).ret_seed0), round(100 * row(ent, mt).clear_seed0, 1)]
                                          for mt in (5e-4, 1e-3, 2e-3, 5e-3, 1e-2, 9.0)} for ent in (0.1, 0.3, 0.6)},
         tight_MI_seed0={f"entropy {ent}, MI<{mt:g}": dict(retained=round(row(ent, mt).ret_seed0 * len(y)), clear=round(100 * row(ent, mt).clear_seed0, 1))
                         for ent in (0.05, 0.3) for mt in (1e-5, 1e-4)})
json.dump(o, open(OUT / "s05_threshold_grid.json", "w"), indent=1)
print(json.dumps(o, indent=1))
