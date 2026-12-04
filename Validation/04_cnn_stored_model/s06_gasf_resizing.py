"""Effect of resizing the GASF matrices to the 224 x 224 network input.

For every hardness and stiffness curve of maps A to E with at least 8 points above 10 nm contact
depth (row filter and Savitzky-Golay smoothing of the inference pipeline), computes the native
GASF size N, the fraction of the signal energy of the normalised curve above the Nyquist limit of
the 224-pixel grid (rFFT bins above 112, curves with N > 224), and the root-mean-square difference
between the curve recovered from the GASF diagonal, sqrt((G_ii + 1) / 2), before and after a
bilinear round trip N -> 224 -> N. Summaries for the labelled curves, for maps A-B and C-D, and for
all curves of the five maps.

Inputs:  Data/Map-A..Map-E/*.txt, Data/training_labels.xlsx
Outputs: Outputs/Validation/04_cnn_stored_model/gasf_resizing_per_curve.csv,
         Outputs/Validation/04_cnn_stored_model/s06_gasf_resizing.json
Article: Methods Section 3.2.1 (N about 860 to 1020 and 270 to 300); Supplementary Section 12
         (N 860-1017 and 267-302; median energy above Nyquist 0.6%, largest 2.3%, 15% above 1% (30% and 1.4%);
         all maps 860-1017, 769-1004, 245-353, 233-319, 270-309, median 0.5%, largest 4.9%, 11% above 1%;
         RMS 0.003, 95th percentile 0.005).
Environment: CNN stack (CPU only).
"""
import json

import numpy as np
import pandas as pd
from PIL import Image

from _helpers import LABELS, MAPS, MIN_LEN, OUT, clean, gasf, read_map, sg, window

lab = pd.read_excel(LABELS)
labelled = set(tuple(n.split("_Test")) for n in lab.test_name)
rows = []
for m in MAPS:
    for t, d0 in read_map(m).items():
        h, s = window(clean(d0))
        if h.size < MIN_LEN:
            continue
        for cv, v in (("H", h), ("S", s)):
            yv = sg(v)
            r = yv.max() - yv.min()
            x = 2 * (yv - yv.min()) / r - 1 if r > 0 else np.zeros_like(yv)
            G, N = gasf(yv), len(x)
            G224 = np.asarray(Image.fromarray(G.astype(np.float32)).resize((224, 224), Image.BILINEAR))
            Gb = np.asarray(Image.fromarray(G224).resize((N, N), Image.BILINEAR))
            d0_ = np.sqrt(np.clip((np.diag(G) + 1) / 2, 0, 1))
            d1_ = np.sqrt(np.clip((np.diag(Gb) + 1) / 2, 0, 1))
            X = np.abs(np.fft.rfft(x - x.mean())) ** 2
            f = np.arange(len(X))
            frac = float(X[f > 112].sum() / X.sum()) if N > 224 and X.sum() > 0 else 0.0
            rows.append(dict(map=m, test=t, labelled=(m, t) in labelled, curve=cv, N=N,
                             rmse=float(np.sqrt(np.mean((d0_ - d1_) ** 2))), frac_above_nyquist=frac))
D = pd.DataFrame(rows)
D.to_csv(OUT / "gasf_resizing_per_curve.csv", index=False)


def summ(q):
    g = q[q.N > 224]
    return dict(n_series=int(len(q)), N_by_map={k: [int(v.N.min()), int(v.N.median()), int(v.N.max())] for k, v in q.groupby("map")},
                frac_series_N_gt_224=float((q.N > 224).mean()), energy_median=float(g.frac_above_nyquist.median()),
                energy_max=float(q.frac_above_nyquist.max()), energy_p95=float(g.frac_above_nyquist.quantile(.95)),
                frac_above_1pct=float((g.frac_above_nyquist > .01).mean()),
                rmse_median=float(q.rmse.median()), rmse_p95=float(q.rmse.quantile(.95)), rmse_max=float(q.rmse.max()))


o = dict(labelled=summ(D[D.labelled]), labelled_AB=summ(D[D.labelled & D["map"].isin(["Map-A", "Map-B"])]),
         labelled_CD=summ(D[D.labelled & D["map"].isin(["Map-C", "Map-D"])]), all_maps=summ(D))
json.dump(o, open(OUT / "s06_gasf_resizing.json", "w"), indent=1)
print(json.dumps(o, indent=1))
