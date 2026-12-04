"""Sensitivity of the stored CNN to an error of the tip area function (map E).

Every map E hardness curve is recomputed with a perturbed contact area,
H' = H / (1 + eps (20 nm / h_c)^q), so that the relative area error is eps at 20 nm and decays with
depth (q = 1 or 2); the contact stiffness is unchanged. The stored network is applied unchanged at
its own window (every point above 10 nm contact depth), with 35 Monte Carlo dropout passes and the
same seed (0) as the unperturbed run. Reports the ROC-AUC against the registered SEM phase, the
mean absolute change of the WC probability and the share of indents whose assigned phase changes.

Inputs:  Data/Map-E/*.txt, Data/Map-E_per_indent_SEM_registration.csv,
         Outputs/CNN/trained_models/Hardmetal-resnet34_custom-2curves.pth,
         Outputs/Validation/04_cnn_stored_model/cache/mc_seeds.npz (s03, unperturbed reference)
Outputs: Outputs/Validation/04_cnn_stored_model/s07_area_function_cnn.json
Article: Supplementary Section 8 and Supplementary Table 3 (CNN columns: ROC-AUC 0.824 unperturbed; e.g.
         eps = -20%, q = 2: 0.773, mean |dP| 0.453, 47.3% phase changed).
Environment: CNN stack (GPU used if available).
"""
import json

import numpy as np
from sklearn.metrics import roc_auc_score

from _helpers import CACHE, OUT, curve_tensor, device, fc_params, features, load_model, mc_dropout, read_map, sem_table

dev = device()
model = load_model(dev)
w, b = fc_params(model)
e = np.load(CACHE / "mc_seeds.npz")
tests = e["tests"]
y = sem_table(tests).sem_phase_WC.values.astype(int)
raw = read_map("Map-E")


def prob(eps, q):
    tf = lambda h, hc_um: h / (1 + eps * (20.0 / (hc_um * 1000.0)) ** q)
    z = features(model, dev, (curve_tensor(raw[str(t)], "direct", h_transform=tf) for t in tests))
    return mc_dropout(z, w, b, 35, 0)["p1"]


base = prob(0.0, 1)
r = dict(baseline_auc=float(roc_auc_score(y, base)), baseline_max_abs_vs_s03=float(np.abs(base - e["p1"][0]).max()))
for eps in (-.2, -.1, .1, .2, .4):
    for q in (1, 2):
        p = prob(eps, q)
        r[f"{eps:+.1f}_q{q}"] = dict(err_100nm=eps * .2 ** q, err_10nm=eps * 2. ** q, auc=float(roc_auc_score(y, p)),
                                     mean_abs_dP=float(np.abs(p - base).mean()), signed_dP=float((p - base).mean()),
                                     phase_changed=float(((p >= .5) != (base >= .5)).mean()), n=int(len(p)))
        print(eps, q, r[f"{eps:+.1f}_q{q}"], flush=True)
json.dump(r, open(OUT / "s07_area_function_cnn.json", "w"), indent=1)
print(json.dumps(r, indent=1))
