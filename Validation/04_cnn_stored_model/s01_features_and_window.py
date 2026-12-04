"""Inference window of the stored CNN and backbone features used by the other scripts of this folder.

Computes, with the stored weights in eval mode, the 1024-d backbone features of the 1078
labelled curves (maps A to D) and of the map E indents, from GASF images of every point above
10 nm contact depth (no upper limit), rendered directly through viridis as in the inference
pipeline; for map E also with the matplotlib rendering used for the training images. Checks
that the eval-mode output reproduces P_eval_mode and logit_diff_eval_mode of the deposited
map E file, and quantifies the effect of the rendering on the map E probabilities.

Inputs:  Data/Map-A..Map-E/*.txt, Data/training_labels.xlsx,
         Outputs/CNN/trained_models/Hardmetal-resnet34_custom-2curves.pth,
         Outputs/CNN/map_E_predictions/Results_mapE_MC_T35_seed0.csv
Outputs: Outputs/Validation/04_cnn_stored_model/cache/features_*.npz,
         Outputs/Validation/04_cnn_stored_model/s01_features_and_window.json
Article: Methods Section 3.1 (window); Methods Section 3.2.1 (GASF resizing); Supplementary Section 12 (rendering check:
         0.0015 mean change, at most one indent changes phase).
Environment: CNN stack (GPU used if available).
"""
import json

import numpy as np
import pandas as pd
import torch

from _helpers import CNN_OUT, OUT, device, eval_logit_diff, fc_params, labelled_features, load_model, mapE_features, sigmoid, compare

dev = device()
model = load_model(dev)
w, b = fc_params(model)

zL, names, y, tr, te = labelled_features(model, dev, "direct")
zE, tests, N = mapE_features(model, dev, "direct")
_, tests_all, _ = mapE_features(model, dev, "direct", registered_only=False)
zM, testsM, _ = mapE_features(model, dev, "mpl")
assert (tests == testsM).all()

ref = pd.read_csv(CNN_OUT / "map_E_predictions" / "Results_mapE_MC_T35_seed0.csv").set_index("Test")
dE = eval_logit_diff(zE, w, b)
pE, pM = sigmoid(dE), sigmoid(eval_logit_diff(zM, w, b))
sel = np.isin(tests, ref.index)

o = dict(window_um=[0.01, "no upper limit"], n_labelled=int(len(names)), n_mapE_valid=int(len(tests)),
         mapE_without_window_data=[int(t) for t in sorted(set(range(625)) - set(tests_all.tolist()))],
         mapE_not_registered=[int(t) for t in sorted(set(tests_all.tolist()) - set(tests.tolist()))],
         mapE_points_in_window=dict(min=int(N.min()), median=float(np.median(N)), max=int(N.max())),
         eval_mode_vs_deposited=dict(P=compare(pE[sel], ref.loc[tests[sel], "P_eval_mode"]),
                                     logit_diff=compare(dE[sel], ref.loc[tests[sel], "logit_diff_eval_mode"])),
         render_direct_vs_mpl_mapE=dict(mean_abs_change=float(np.abs(pE - pM).mean()),
                                        r=float(np.corrcoef(pE, pM)[0, 1]),
                                        n_phase_changed=int(((pE >= .5) != (pM >= .5)).sum())))
json.dump(o, open(OUT / "s01_features_and_window.json", "w"), indent=1)
print(json.dumps(o, indent=1))
