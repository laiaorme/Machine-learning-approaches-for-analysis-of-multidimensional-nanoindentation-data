"""Stored CNN on its labelled test partition (216 curves) and post-hoc calibration of its output.

Rebuilds the dataset order and the train/test partition of the training script (862/216,
train_test_split(test_size=0.2, random_state=42)) and checks them against the deposited split
files. Computes the eval-mode (deterministic) test and training accuracy, the test metrics with
95% percentile intervals from 5000 bootstrap resamples (inputs rendered directly through viridis, and
for comparison with the matplotlib rendering of the training images), the mean difference between the Monte
Carlo dropout mean (T = 35, ten runs) and the eval-mode output on the test curves, and the
calibration of the eval-mode output: expected calibration error (ten equal-width bins) and Brier
score of the uncalibrated output and of temperature, Platt and isotonic scaling fitted by
stratified 5-fold cross-validation on the 216 curves. Calibrators fitted on all 216 curves are
then applied to map E (mean change, assigned phase changed, ECE against the registered SEM
phase), and calibrators fitted out of fold against the SEM phase itself are reported for contrast.

Inputs:  cached features from s01_features_and_window.py, Data/Map-E_per_indent_SEM_registration.csv,
         Outputs/CNN/test_set_results/{train_split.csv, test_split.csv, test216_predictions_calibration.csv,
         calibration_test216.json}
Outputs: Outputs/Validation/04_cnn_stored_model/test216_predictions_calibration.csv,
         Outputs/Validation/04_cnn_stored_model/s02_test216_and_calibration.json
Article: Results Section 4.3 (96.3% test, 99.1% training partition); Supplementary Table 1 (CNN rows);
         Supplementary Section 3 (ECE 0.033 -> 0.028/0.027/0.027, Brier 0.028/0.028/0.028/0.032,
         MC mean differs by 0.003; map E changes 0.027/0.027/0.034, phase 0/0.5/4.3%, ECE vs SEM 0.20,
         SEM-fitted calibrators 0.20 to 0.38 and up to 35%).
Environment: CNN stack.
"""
import json

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, brier_score_loss, f1_score, roc_auc_score

from _helpers import (CNN_OUT, OUT, compare, device, ece, eval_logit_diff, fc_params, fit_calibrators, labelled_features,
                      load_model, mapE_features, mc_dropout, out_of_fold, sem_table, sigmoid)

dev = device()
model = load_model(dev)
w, b = fc_params(model)
zL, names, y, tr, te = labelled_features(model, dev, "direct")
base = np.array([n.rsplit("_", 1)[0] for n in names])

# partition against the deposited split files (same order)
S = CNN_OUT / "test_set_results"
dep_te, dep_tr = pd.read_csv(S / "test_split.csv"), pd.read_csv(S / "train_split.csv")
o = dict(partition_matches_deposit=dict(test=bool((dep_te.test_name.values == base[te]).all() and (dep_te.label.values == y[te]).all()),
                                        train=bool(sorted(dep_tr.test_name) == sorted(base[tr]))),
         n_train=int(len(tr)), n_test=int(len(te)), n_test_WC=int(y[te].sum()))


def test_metrics(p):
    """Eval-mode accuracy on both partitions and test metrics with 5000-resample bootstrap intervals."""
    pr = (p >= .5).astype(int)
    yt, pt, prt = y[te], p[te], pr[te]
    r = dict(test_correct=int((prt == yt).sum()), test_acc=float((prt == yt).mean()),
             train_correct=int((pr[tr] == y[tr]).sum()), train_acc=float((pr[tr] == y[tr]).mean()),
             test_bacc=float(balanced_accuracy_score(yt, prt)), test_f1_WC=float(f1_score(yt, prt)),
             test_auc=float(roc_auc_score(yt, pt)), test_brier=float(brier_score_loss(yt, pt)))
    rng = np.random.default_rng(0)
    B = []
    for _ in range(5000):
        j = rng.integers(0, len(yt), len(yt))
        if len(set(yt[j])) == 2:
            pj = (pt[j] >= .5).astype(int)
            B.append([(pj == yt[j]).mean(), balanced_accuracy_score(yt[j], pj), f1_score(yt[j], pj), roc_auc_score(yt[j], pt[j]), ((pt[j] - yt[j]) ** 2).mean()])
    r["ci95_acc_bacc_f1_auc_brier"] = np.percentile(np.array(B), [2.5, 97.5], axis=0).T.tolist()
    return r


z = eval_logit_diff(zL, w, b)
p = sigmoid(z)
yt, pt = y[te], p[te]
o["eval_mode"] = test_metrics(p)
# the same with the matplotlib rendering of the training images
zLm = labelled_features(model, dev, "mpl")[0]
o["eval_mode_training_image_rendering"] = test_metrics(sigmoid(eval_logit_diff(zLm, w, b)))

# Monte Carlo dropout mean (T = 35, seeds 0-9) against the eval-mode output on the test curves
pmc = np.mean([mc_dropout(zL[te], w, b, 35, s)["p1"] for s in range(10)], axis=0)
o["mc_mean_vs_eval_mode_test216"] = dict(mean_abs_diff=float(np.abs(pmc - pt).mean()), test_correct_mc=int(((pmc >= .5) == yt).sum()))

# calibration on the 216 test curves (stratified 5-fold, out of fold)
P, Ts = out_of_fold(z[te], yt)
cal = {k: dict(ECE=ece(v, yt), Brier=float(brier_score_loss(yt, v)), AUC=float(roc_auc_score(yt, v)), acc=float(((v >= .5) == yt).mean()))
       for k, v in P.items()}
cal["T_folds"] = Ts
pred = pd.DataFrame(dict(name=names[te], label=yt, z_stored=z[te], **{f"P_{k}": v for k, v in P.items()}))
pred.to_csv(OUT / "test216_predictions_calibration.csv", index=False)

# calibrators fitted on all 216 curves, applied to map E (eval-mode logit difference)
zE_feat, tests, _ = mapE_features(model, dev, "direct")
F = sem_table(tests)
ysem = F.sem_phase_WC.values.astype(int)
zE = eval_logit_diff(zE_feat, w, b)
p0 = sigmoid(zE)
t, lr, apply = fit_calibrators(z[te], yt)
cal["fit_on_test216_apply_to_mapE"] = dict(T=float(t), platt=[float(lr.coef_[0, 0]), float(lr.intercept_[0])])
for k, f in apply.items():
    q = f(zE)
    cal["fit_on_test216_apply_to_mapE"][k] = dict(mean_abs_change=float(np.abs(q - p0).mean()), p95_change=float(np.quantile(np.abs(q - p0), .95)),
                                                  phase_flip=float(((q >= .5) != (p0 >= .5)).mean()), AUC=float(roc_auc_score(ysem, q)), ECE_vs_SEM=ece(q, ysem))
o["calibration_test216"] = cal

# map E against the registered SEM phase: uncalibrated ECE, and calibrators fitted out of fold on the SEM phase itself
PE, TsE = out_of_fold(zE, ysem)
o["mapE_vs_SEM"] = {k: dict(ECE=ece(v, ysem), mean_abs_change=float(np.abs(v - p0).mean()), phase_flip=float(((v >= .5) != (p0 >= .5)).mean()))
                    for k, v in PE.items()}

# comparison with the deposited files
dep = pd.read_csv(S / "test216_predictions_calibration.csv")
dj = json.load(open(S / "calibration_test216.json"))
o["vs_deposited"] = dict(names_equal=bool((dep.name.values == pred.name.values).all()),
                         **{c: compare(pred[c], dep[c]) for c in dep.columns if c.startswith(("z_", "P_"))},
                         ECE=({k: [cal[k]["ECE"], dj[k]["ECE"]] for k in P}))
json.dump(o, open(OUT / "s02_test216_and_calibration.json", "w"), indent=1)
print(json.dumps(o, indent=1))
