"""Monte Carlo dropout inference of the stored CNN on evaluation map E.

Runs T = 35 Monte Carlo dropout passes (dropout p = 0.5 active, backbones in eval mode) for the
624 valid map E indents with seeds 0 to 49, plus one run of 5000 passes (seed 12345) as the
large-T reference. The seed-0 run is written in the format of the deposited
Results_mapE_MC_T35_seed0.csv and compared with it; it also gives the ROC-AUC of the WC
probability against the registered SEM phase (with a 5000-resample bootstrap interval) and the
phase agreement on the clear-phase indents (WC area fraction < 0.2 or > 0.8).

Inputs:  cached features from s01_features_and_window.py, Data/Map-E_per_indent_SEM_registration.csv,
         Outputs/CNN/map_E_predictions/Results_mapE_MC_T35_seed0.csv
Outputs: Outputs/Validation/04_cnn_stored_model/Results_mapE_MC_T35_seed0.csv,
         Outputs/Validation/04_cnn_stored_model/cache/mc_seeds.npz (used by s04, s05, s08),
         Outputs/Validation/04_cnn_stored_model/s03_mapE_mc_dropout.json
Article: Methods Section 3.2.1 (T = 35, one run with a fixed seed, repeated over 50 seeds); Figures 5e and 7d;
         Supplementary Table 1 (CNN ROC-AUC vs SEM 0.824 [0.788, 0.859], clear-phase agreement 93.8%).
Environment: CNN stack (the Monte Carlo passes run on the CPU with a seeded torch.Generator).
"""
import json

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from _helpers import CACHE, CNN_OUT, OUT, compare, device, entropy, eval_logit_diff, fc_params, load_model, mapE_features, mc_dropout, sem_table, sigmoid

dev = device()
model = load_model(dev)
w, b = fc_params(model)
z, tests, _ = mapE_features(model, dev, "direct")
F = sem_table(tests)
y, clear = F.sem_phase_WC.values.astype(int), F.clear.values

T, SEEDS = 35, 50
runs = [mc_dropout(z, w, b, T, s) for s in range(SEEDS)]
A = {k: np.array([r[k] for r in runs]) for k in runs[0]}

# large-T reference: 5000 passes, accumulated without storing them
g = torch.Generator().manual_seed(12345)
zd = z.double()
Ps, Hs, p2, Tinf = np.zeros((len(tests), 2)), np.zeros(len(tests)), np.zeros(len(tests)), 5000
for _ in range(Tinf):
    mk = (torch.rand(zd.shape, generator=g) >= .5).double() * 2.0
    pr = torch.softmax((zd * mk) @ w.T + b, 1).numpy()
    Ps += pr; Hs += entropy(pr); p2 += pr[:, 1] ** 2
mean = Ps / Tinf
inf = dict(p1=mean[:, 1], H_mean=entropy(mean), mean_H=Hs / Tinf)
inf["MI"] = inf["H_mean"] - inf["mean_H"]

dlog = eval_logit_diff(z, w, b)
np.savez_compressed(CACHE / "mc_seeds.npz", tests=tests, T=T, zdiff=dlog, **A, **{f"inf_{k}": v for k, v in inf.items()})

r0 = runs[0]
res = pd.DataFrame(dict(Test=tests, T=T, Class_1_mean=r0["p1"], Class_1_std=r0["std1"], H_mean=r0["H_mean"], mean_H=r0["mean_H"],
                        mutual_info=r0["MI"], P_eval_mode=sigmoid(dlog), logit_diff_eval_mode=dlog))
res.to_csv(OUT / "Results_mapE_MC_T35_seed0.csv", index=False)

dep = pd.read_csv(CNN_OUT / "map_E_predictions" / "Results_mapE_MC_T35_seed0.csv")
p = r0["p1"]
rng = np.random.default_rng(0)
B = []
for _ in range(5000):
    j = rng.integers(0, len(y), len(y))
    if len(set(y[j])) == 2:
        B.append(roc_auc_score(y[j], p[j]))
o = dict(n=int(len(tests)), T=T, seeds=SEEDS,
         vs_deposited=dict(tests_equal=bool((dep.Test.values == tests).all()),
                           **{c: compare(res[c], dep[c]) for c in dep.columns if c not in ("Test", "T")},
                           n_phase_differs=int(((res.Class_1_mean >= .5) != (dep.Class_1_mean >= .5)).sum())),
         seed0=dict(auc_SEM=float(roc_auc_score(y, p)), auc_ci95=np.percentile(B, [2.5, 97.5]).tolist(),
                    clear_agreement=float(((p >= .5) == y)[clear].mean()), n_clear=int(clear.sum()),
                    frac_pred_WC=float((p >= .5).mean()), frac_between_0p1_0p9=float(((p > .1) & (p < .9)).mean())),
         auc_SEM_over_seeds=dict(mean=float(np.mean([roc_auc_score(y, a) for a in A["p1"]])),
                                 min=float(np.min([roc_auc_score(y, a) for a in A["p1"]])),
                                 max=float(np.max([roc_auc_score(y, a) for a in A["p1"]]))),
         eval_mode_auc_SEM=float(roc_auc_score(y, sigmoid(dlog))))
json.dump(o, open(OUT / "s03_mapE_mc_dropout.json", "w"), indent=1)
print(json.dumps(o, indent=1))
