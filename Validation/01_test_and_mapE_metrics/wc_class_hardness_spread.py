"""Hardness spread within the WC class and its relation to the Random Forest WC probability.

Computes:
  - for the 588 labelled WC curves (maps A to D): mean and sample standard deviation (ddof = 1) of the
    hardness at the last point of the 20 to 100 nm contact-depth window, and the Spearman
    correlation between that hardness and the WC probability of the stored PCA-Random Forest
    (curves preprocessed with Pipelines/RF/functions.py, 20 to 100 nm, resampled to the common
    length of the labelled set);
  - for the clearly WC indents of map E (WC area fraction > 0.8): the 5th and 95th percentiles of
    the depth-averaged hardness, the fraction assigned to WC by the Random Forest (P(WC) >= 0.5),
    and the Spearman correlation of the Random Forest and CNN probabilities with that hardness.

Inputs:  Data/training_labels.xlsx, Data/Map-A ... Data/Map-D (curve files),
         Outputs/RF/trained_models/{random_forest_model.pkl, pca_stiff.pkl, pca_hard.pkl},
         Data/Map-E_per_indent_SEM_registration.csv
Outputs: Outputs/Validation/01_test_and_mapE_metrics/wc_class_hardness_spread.json
Article: Section 4.2 (the WC class groups all grain orientations; the Random Forest probability does not follow
         the hardness spread within it); Supplementary Section 4 (Spearman rho = -0.05 among the 588 labelled
         WC curves; 211 clearly WC indents, 15.9 to 29.8 GPa, 90.5% assigned to WC, rho = -0.08
         (P = 0.23) for the forest and 0.24 (P < 0.001) for the network).
Environment: exact RF stack (scikit-learn 1.5.0, NumPy 1.26.4), required to load the stored forest; CPU only.
"""
import sys

import joblib
import numpy as np
from scipy import stats

from _helpers import ROOT, clear_mask, load_map_e, raw_hardness_window, write_json

sys.path.insert(0, str(ROOT / "Pipelines" / "RF"))
from functions import downsample_equispaced, get_test_filepath, load_labels, process_test_file  # noqa: E402

DEPTH_MIN_NM, DEPTH_MAX_NM = 20.0, 100.0
DATA = ROOT / "Data"
MODELS = ROOT / "Outputs" / "RF" / "trained_models"

names, labels = load_labels(DATA / "training_labels.xlsx")
stiff, hard, h_end, y = [], [], [], []
for name, label in zip(names, labels):
    path = get_test_filepath(str(DATA), str(name).strip())
    res = process_test_file(path, depth_min_nm=DEPTH_MIN_NM, depth_max_nm=DEPTH_MAX_NM)
    if res is None or len(res[0]) < 5:
        continue
    stiff.append(res[0])
    hard.append(res[1])
    h_end.append(raw_hardness_window(path, DEPTH_MIN_NM, DEPTH_MAX_NM)[1][-1])
    y.append(int(label))
y, h_end = np.array(y), np.array(h_end)

clf = joblib.load(MODELS / "random_forest_model.pkl")
pca_stiff = joblib.load(MODELS / "pca_stiff.pkl")
pca_hard = joblib.load(MODELS / "pca_hard.pkl")
target_len = min(min(len(s) for s in stiff), min(len(h) for h in hard))
assert target_len == pca_stiff.n_features_in_ == pca_hard.n_features_in_
XS = np.vstack([downsample_equispaced(s, target_len) for s in stiff])
XH = np.vstack([downsample_equispaced(h, target_len) for h in hard])
p_wc = clf.predict_proba(np.hstack([pca_stiff.transform(XS), pca_hard.transform(XH)]))[:, list(clf.classes_).index(1)]

wc = y == 1
rho, p_rho = stats.spearmanr(p_wc[wc], h_end[wc])
out = dict(labelled=dict(n_curves=int(len(y)), n_WC=int(wc.sum()), target_len=int(target_len),
                         H_end_mean_GPa=float(h_end[wc].mean()), H_end_sd_GPa=float(h_end[wc].std(ddof=1)),
                         H_end_sd_ddof0_GPa=float(h_end[wc].std()),
                         spearman_P_vs_H_end_within_WC=float(rho), spearman_P=float(p_rho)))

D = load_map_e()
cw = (D.wc_fraction.values > 0.8) & clear_mask(D.wc_fraction.values)
H = D.H_GPa.values[cw]
r_rf = stats.spearmanr(D.RF_pWC.values[cw], H)
r_cnn = stats.spearmanr(D.CNN_pWC.values[cw], H)
out["mapE_clear_WC"] = dict(n=int(cw.sum()), H_p05_GPa=float(np.percentile(H, 5)), H_p95_GPa=float(np.percentile(H, 95)),
                            RF_frac_assigned_WC=float((D.RF_pWC.values[cw] >= 0.5).mean()),
                            spearman_RF_vs_H=float(r_rf[0]), spearman_RF_P=float(r_rf[1]),
                            spearman_CNN_vs_H=float(r_cnn[0]), spearman_CNN_P=float(r_cnn[1]))

path = write_json("wc_class_hardness_spread.json", out)
L, M = out["labelled"], out["mapE_clear_WC"]
print(f"labelled WC curves {L['n_WC']} of {L['n_curves']} (L = {L['target_len']}): H at window end "
      f"{L['H_end_mean_GPa']:.1f} +/- {L['H_end_sd_GPa']:.1f} GPa; Spearman(P, H) = {L['spearman_P_vs_H_end_within_WC']:.2f} "
      f"(P = {L['spearman_P']:.2f})")
print(f"map E clearly WC indents {M['n']}: H {M['H_p05_GPa']:.1f} to {M['H_p95_GPa']:.1f} GPa (5th-95th); "
      f"RF assigns {100 * M['RF_frac_assigned_WC']:.1f}% to WC; rho RF {M['spearman_RF_vs_H']:.2f} (P = {M['spearman_RF_P']:.2f}), "
      f"rho CNN {M['spearman_CNN_vs_H']:.2f} (P = {M['spearman_CNN_P']:.1e})")
print("written", path.relative_to(path.parents[3]))
