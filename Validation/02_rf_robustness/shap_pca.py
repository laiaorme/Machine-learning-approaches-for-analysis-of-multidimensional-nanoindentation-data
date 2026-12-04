"""PCA variance, depth-resolved loadings and TreeSHAP attributions of the stored PCA-Random Forest.

Computes, with the stored model (Outputs/RF/trained_models):
  - explained variance ratios of the hardness and stiffness PCAs, checked against
    Outputs/RF/interpretability_outputs/pca_variance.xlsx and {hardness,stiffness}_loadings.txt;
  - descriptors of the loadings of PC1-PC4 (H, S) and PC6 (H) on the 20 to 100 nm depth axis
    (values at the ends, extrema, zero crossings, share of squared loading by depth range);
  - variance and mean of the normalised training curves at selected depths;
  - mean |SHAP| ranking of the 20 PCA features on the training curves, test curves, all labelled
    curves and the 624 indents of map E; the three strongest interaction partners of PC1/PC2 (H, S);
  - the score of PC1H at which its SHAP value changes sign, and the fractions of labelled WC and
    binder curves on either side of a score of -1;
  - PC2H scores by probability band on map E and by class and acquisition condition;
  - depth occlusion: mean |change of P(WC)| when a 10 nm segment of one normalised curve is replaced
    by the training mean;
  - median contact depth reached at 25, 50, 75 and 100% of the resampled index, by condition, and
    the number of points per curve in the window, by map.
The result is compared key by key with the deposited Outputs/RF/interpretability_outputs/shap_pca_results.json.

Inputs: Data/Map-A..E, Data/training_labels.xlsx, Data/Map-E_per_indent_SEM_registration.csv,
        Outputs/RF/trained_models, Outputs/RF/interpretability_outputs.
Output: Outputs/Validation/02_rf_robustness/shap_pca.json
Article: Section 4.4.1 and Figure 6 of the main text (PC1H leads, then PC2H; sign change of the PC1H
         contribution near a score of -1); Supplementary Fig. 6a (loadings and their sign changes);
         Supplementary Section 4 and Discussion (depth occlusion on map E: 0.21 for the 90 to 100 nm
         hardness segment, 0.04 to 0.08 for other hardness and 0.01 to 0.03 for stiffness segments).
Environment: exact RF stack (scikit-learn 1.5.0, NumPy 1.26.4, shap 0.46).
"""
import json
import warnings

import joblib
import numpy as np
import pandas as pd
import shap
from scipy import stats
from sklearn.metrics import roc_auc_score

import _helpers as h

warnings.filterwarnings("ignore")
h.load_raw([f"{m}_{t}" for m in "ABCDE" for t in range(625)])
M, IO = h.OUT_RF / "trained_models", h.OUT_RF / "interpretability_outputs"
clf, ps, ph = joblib.load(M / "random_forest_model.pkl"), joblib.load(M / "pca_stiff.pkl"), joblib.load(M / "pca_hard.pkl")
XS, XH, lab, L = h.build(); y = lab.label.values; tr, te = h.split(y)
E = h.map_e(); T = E.index.values; XSE, XHE, _ = h.map_matrix("E", L)
names = [f"PC{i + 1}_S" for i in range(10)] + [f"PC{i + 1}_H" for i in range(10)]
o = {}

# ---- variance and loadings
o["evr"] = dict(H=ph.explained_variance_ratio_.round(5).tolist(), S=ps.explained_variance_ratio_.round(5).tolist(),
                Hcum=np.cumsum(ph.explained_variance_ratio_).round(4).tolist(), Scum=np.cumsum(ps.explained_variance_ratio_).round(4).tolist())
pv = pd.read_excel(IO / "pca_variance.xlsx", sheet_name=None)
o["pca_variance_xlsx_maxdiff"] = dict(H=float(np.abs(pv["hardness"].explained_variance_ratio.values - ph.explained_variance_ratio_).max()),
                                      S=float(np.abs(pv["stiffness"].explained_variance_ratio.values - ps.explained_variance_ratio_).max()))
lh, ls = pd.read_csv(IO / "hardness_loadings.txt", sep="\t"), pd.read_csv(IO / "stiffness_loadings.txt", sep="\t")
o["loadings_txt_maxdiff"] = dict(H=float(np.abs(lh.iloc[:, 1:].values.T - ph.components_).max()), S=float(np.abs(ls.iloc[:, 1:].values.T - ps.components_).max()))
d = np.linspace(20, 100, L)


def describe(v):
    z = np.where(np.diff(np.sign(v)) != 0)[0]
    zero = [float(np.interp(0, sorted([v[i], v[i + 1]]), [d[i], d[i + 1]] if v[i] < v[i + 1] else [d[i + 1], d[i]])) for i in z]
    sq = v ** 2 / (v ** 2).sum(); a = np.abs(v); hm = d[a >= 0.9 * a.max()]
    return dict(v20=float(v[0]), v100=float(v[-1]), vmax=float(v.max()), dmax=float(d[np.argmax(v)]), vmin=float(v.min()), dmin=float(d[np.argmin(v)]),
                zero_cross=zero, n_sign_changes=len(z), d_absmax=float(d[a.argmax()]), range_abs_ge_90pct=[float(hm.min()), float(hm.max())],
                share_sq_20_40=float(sq[(d >= 20) & (d < 40)].sum()), share_sq_40_100=float(sq[d >= 40].sum()),
                share_sq_60_90=float(sq[(d >= 60) & (d <= 90)].sum()), share_sq_90_100=float(sq[d >= 90].sum()))


o["loadings"] = {f"PC{k + 1}_H": describe(ph.components_[k]) for k in range(4)} | {f"PC{k + 1}_S": describe(ps.components_[k]) for k in range(4)} | {"PC6_H": describe(ph.components_[5])}
idx = lambda dd: int(np.argmin(np.abs(d - dd)))
o["input_variance_by_depth"] = {nm: {int(dd): float(np.var(X[tr][:, idx(dd)])) for dd in (20, 30, 40, 60, 80, 90, 95, 100)} for nm, X in [("H", XH), ("S", XS)]}
o["input_mean_by_depth"] = {nm: {int(dd): float(np.mean(X[tr][:, idx(dd)])) for dd in (20, 40, 60, 80, 100)} for nm, X in [("H", XH), ("S", XS)]}

# ---- SHAP (positive class WC)
Zf = lambda a, b: np.hstack([ps.transform(a), ph.transform(b)])
pops = dict(train=Zf(XS[tr], XH[tr]), test=Zf(XS[te], XH[te]), labelled=Zf(XS, XH), mapE=Zf(XSE, XHE))
ex = shap.TreeExplainer(clf); res, sv = {}, {}
for k, Z in pops.items():
    v = ex.shap_values(Z, check_additivity=False); v = v[1] if isinstance(v, list) else (v[:, :, 1] if v.ndim == 3 else v)
    sv[k] = v; imp = np.abs(v).mean(0); order = np.argsort(-imp)
    res[k] = dict(n=len(Z), ranking=[(names[i], round(float(imp[i]), 4)) for i in order[:10]], share_H=float(imp[10:].sum() / imp.sum()), share_S=float(imp[:10].sum() / imp.sum()),
                  PC1H_range=[float(Z[:, 10].min()), float(Z[:, 10].max())], PC2H_range=[float(Z[:, 11].min()), float(Z[:, 11].max())],
                  PC1S_range=[float(Z[:, 0].min()), float(Z[:, 0].max())], PC2S_range=[float(Z[:, 1].min()), float(Z[:, 1].max())],
                  shap_PC1H_range=[float(v[:, 10].min()), float(v[:, 10].max())])
o["shap"] = res
inter = {}
for k in ["train", "mapE"]:
    v = ex.shap_interaction_values(pops[k]); v = v[1] if isinstance(v, list) else (v[:, :, :, 1] if v.ndim == 4 else v)
    m = np.abs(v).mean(0); np.fill_diagonal(m, 0)
    inter[k] = {nm: [(names[j], round(float(m[names.index(nm), j]), 5)) for j in np.argsort(-m[names.index(nm)])[:3]] for nm in ["PC1_H", "PC2_H", "PC1_S", "PC2_S"]}
o["interaction_partners"] = inter

# ---- sign change of the PC1H contribution (map E) and class split of the labelled scores at -1
zE, sE = pops["mapE"][:, 10], sv["mapE"][:, 10]; oz = np.argsort(zE)
k = np.where(np.diff(np.sign(pd.Series(sE[oz]).rolling(25, center=True, min_periods=1).median().values)) != 0)[0]
zl = pops["labelled"][:, 10]
o["PC1H_sign_change"] = dict(score_at_sign_change_mapE=[float(0.5 * (zE[oz][i] + zE[oz][i + 1])) for i in k],
                             WC_below_minus1=float((zl[y == 1] < -1).mean()), binder_above_minus1=float((zl[y == 0] > -1).mean()))

# ---- PC2H by probability band and by class/condition
Pp = clf.predict_proba(pops["mapE"])[:, 1]; Zm, Zl = pops["mapE"], pops["labelled"]
g = lambda z, mk: dict(n=int(mk.sum()), mean=float(z[mk].mean()), median=float(np.median(z[mk])))
AB = np.isin(lab["map"], ["A", "B"]); CD = ~AB
o["PC2H_vs_class"] = dict(mapE_Pgt09=g(Zm[:, 11], Pp > 0.9), mapE_Plt01=g(Zm[:, 11], Pp < 0.1), mapE_mid=g(Zm[:, 11], (Pp > 0.3) & (Pp < 0.7)),
                          mapE_P_01_03=g(Zm[:, 11], (Pp >= 0.1) & (Pp <= 0.3)), mapE_P_07_09=g(Zm[:, 11], (Pp >= 0.7) & (Pp <= 0.9)),
                          labelled_WC=g(Zl[:, 11], y == 1), labelled_B=g(Zl[:, 11], y == 0),
                          spearman_PC2H_vs_absP05_mapE=float(stats.spearmanr(Zm[:, 11], np.abs(Pp - 0.5))[0]), corr_PC1H_PC2H_mapE=float(np.corrcoef(Zm[:, 10], Zm[:, 11])[0, 1]),
                          PC1H_sign_vs_class_labelled=dict(WC_frac_PC1H_neg=float((Zl[y == 1, 10] < 0).mean()), B_frac_PC1H_pos=float((Zl[y == 0, 10] > 0).mean()), auc_PC1H=float(roc_auc_score(y, -Zl[:, 10]))),
                          PC2H_by_setting=dict(WC_AB=float(np.median(Zl[(y == 1) & AB, 11])), WC_CD=float(np.median(Zl[(y == 1) & CD, 11])),
                                               B_AB=float(np.median(Zl[(y == 0) & AB, 11])), B_CD=float(np.median(Zl[(y == 0) & CD, 11]))))

# ---- depth occlusion
meanS, meanH = XS[tr].mean(0), XH[tr].mean(0); occ = {}
for nm, (A_, B_) in dict(test=(XS[te], XH[te]), mapE=(XSE, XHE)).items():
    base = clf.predict_proba(Zf(A_, B_))[:, 1]; r = {}
    for e0 in range(20, 100, 10):
        k = (d >= e0) & (d < e0 + 10 if e0 < 90 else d <= 100)
        a2 = A_.copy(); a2[:, k] = meanS[k]; b2 = B_.copy(); b2[:, k] = meanH[k]
        r[f"{e0}-{e0 + 10}"] = dict(S=float(np.abs(clf.predict_proba(Zf(a2, B_))[:, 1] - base).mean()), H=float(np.abs(clf.predict_proba(Zf(A_, b2))[:, 1] - base).mean()))
    occ[nm] = r
o["depth_occlusion_mean_abs_dP"] = occ

# ---- resampled index to contact depth, and curve length per map
ii = (np.array([0.25, 0.5, 0.75, 1.0]) * (L - 1)).astype(int); out = {}
for tag in ["AB", "CD", "E"]:
    keys = [f"E_{t}" for t in T] if tag == "E" else lab.key[lab["map"].isin(list(tag))]
    D = [h.ds(h.curve(k)[0], L, np.float64)[ii] for k in keys]
    out[tag] = dict(zip(["q25", "q50", "q75", "end"], np.median(D, axis=0).round(1).tolist()))
o["index_to_depth_nominal_40_60_80_100"] = out
o["curve_len"] = {m: dict(zip(["min", "median", "max"], np.percentile([n for n in (len(h.curve(f"{m}_{t}")[0]) for t in range(625)) if n > 0], [0, 50, 100]).tolist())) for m in "ABCDE"}


# ---- comparison with the deposited result file
def maxdiff(a, b):
    if isinstance(a, dict):
        return max([maxdiff(a[k], b[k]) for k in a if k in b] + [0.0])
    if isinstance(a, (list, tuple)):
        return max([maxdiff(x, z) for x, z in zip(a, b)] + [0.0])
    if isinstance(a, str):
        return 0.0 if a == b else float("inf")
    return abs(float(a) - float(b))


dep = json.load(open(IO / "shap_pca_results.json", encoding="utf-8"))
mine = json.loads(json.dumps(o, default=lambda x: x.item() if hasattr(x, "item") else list(x)))
o["max_abs_diff_to_deposited_json"] = {k: maxdiff(mine[k], dep[k]) for k in dep if k in mine}
o["article"] = {"SHAP ranking map E (top 4)": [r[0] for r in res["mapE"]["ranking"][:4]],
                "PC1H sign change (score)": [round(v, 2) for v in o["PC1H_sign_change"]["score_at_sign_change_mapE"]],
                "labelled WC below -1 / binder above -1": f'{100 * o["PC1H_sign_change"]["WC_below_minus1"]:.0f}% / {100 * o["PC1H_sign_change"]["binder_above_minus1"]:.0f}%'}
h.save("shap_pca", o)
