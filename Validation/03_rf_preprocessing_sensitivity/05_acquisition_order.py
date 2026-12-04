"""Acquisition order and spatial correlation of the WC probability of the trained forest.

The deposited PCA-Random Forest is applied to every indent of maps A to E and its WC
probability placed on the 25 x 25 grid (boustrophedon scan). For each indent whose
predecessor in acquisition order lies in the same row, the absolute probability difference
to that predecessor is paired with the difference to the equidistant neighbour in the
previous row, acquired about 26 indents earlier; the two are compared with the Wilcoxon
signed-rank test (all pairs, and pairs whose adjacent-row neighbour is at least 10 indents
older). A dependence on acquisition order (drift, tip pick-up) would make the predecessor
more similar. The Pearson correlation of the probability between 4-connected neighbours is
also reported, over all indents and over pairs of unlabelled indents only.
Inputs:  Data/Map-A..Map-E, Data/training_labels.xlsx, Outputs/RF/trained_models/*.pkl
Output:  Outputs/Validation/03_rf_preprocessing_sensitivity/05_acquisition_order.json
Supports: Supplementary Section 15 (neighbour correlation of the WC probability, 0.04 on the
         evaluation map; 0.17 and 0.15 over all indents of maps A and B).
Additional check (not quoted in the article): effect of acquisition order, Wilcoxon
         P = 0.23 to 0.83 over the five maps.
Environment: exact RF stack (scikit-learn 1.5.0, NumPy 1.26.4).
"""
import numpy as np
import pandas as pd
from scipy import stats

import _helpers as h

_, _, _, L = h.build()
M = h.stored_model()
lab = h.labels()
o = {}
for m in h.MAPS:
    XS, XH, T = h.map_matrix(m, L)
    P = pd.Series(h.proba(M, XS, XH), index=T).reindex(range(625)).values
    g = np.full((25, 25), np.nan); order = np.full((25, 25), -1); u = np.zeros((25, 25), bool)
    labelled = set(lab.t[lab["map"] == m])
    for t in range(625):
        r, c = h.grid(t); g[r, c] = P[t]; order[r, c] = t; u[r, c] = t not in labelled
    res = dict(n_indents=int(np.isfinite(P).sum()))
    for minlag in (1, 10):
        prev, adj, lag = [], [], []
        for t in range(1, 625):
            (r, c), (rp, cp) = h.grid(t), h.grid(t - 1)
            if rp != r or r == 0 or t - order[r - 1, c] < minlag:
                continue
            if np.isnan(g[r, c]) or np.isnan(g[rp, cp]) or np.isnan(g[r - 1, c]):
                continue
            prev.append(abs(g[r, c] - g[rp, cp])); adj.append(abs(g[r, c] - g[r - 1, c])); lag.append(t - order[r - 1, c])
        res[f"min_lag_{minlag}"] = dict(n_pairs=len(prev), mean_abs_dP_previous=float(np.mean(prev)),
                                        mean_abs_dP_adjacent_row=float(np.mean(adj)),
                                        median_lag_adjacent_row=float(np.median(lag)),
                                        wilcoxon_P=float(stats.wilcoxon(prev, adj).pvalue))
    for tag, sel in (("all", np.ones_like(u)), ("unlabelled", u)):
        pairs = [(g[i, j], g[i + di, j + dj]) for i in range(25) for j in range(25) for di, dj in ((0, 1), (1, 0))
                 if i + di < 25 and j + dj < 25 and sel[i, j] and sel[i + di, j + dj]
                 and np.isfinite(g[i, j]) and np.isfinite(g[i + di, j + dj])]
        a = np.array(pairs)
        res[f"neighbour_corr_{tag}"] = dict(n_pairs=len(a), r=float(np.corrcoef(a.T)[0, 1]))
    o[m] = res
o["wilcoxon_P_range_min_lag_1"] = [min(o[m]["min_lag_1"]["wilcoxon_P"] for m in h.MAPS),
                                   max(o[m]["min_lag_1"]["wilcoxon_P"] for m in h.MAPS)]
h.save("05_acquisition_order", o)
