"""Compute time of the PCA-Random Forest route.

Measures, on the machine where it is run (wall clock, run with no other load):
  - serial parsing and smoothing of the 1078 labelled curves and of the 625 curves of map E with
    process_test_file of Pipelines/RF/functions.py (20 to 100 nm);
  - fitting of the two PCAs and the 300-tree forest (median of 7 repeats, all cores; and one fit on a
    single core);
  - prediction of the 216 test curves and of the 624 indents of map E (median of 7 repeats).
The quantity quoted in Table 3 is the fit plus the prediction of map E. Values depend on the hardware;
the article values were obtained on an Intel Core i7-13700 workstation with 48 GB of memory.

Inputs: Data/Map-A..E, Data/training_labels.xlsx.
Output: Outputs/Validation/02_rf_robustness/compute_time.json
Article: Table 3 of the main text (PCA + Random Forest compute time, about 0.4 s); Methods, Section 3.2.2.
Environment: exact RF stack (scikit-learn 1.5.0, NumPy 1.26.4).
"""
import os
import platform
import time

import numpy as np
from sklearn.decomposition import PCA

import _helpers as h

lab = h.labels()
files = {m: h._files(m) for m in "ABCDE"}
paths = [files[r["map"]][r.t] for _, r in lab.iterrows()]
t0 = time.perf_counter(); _ = [h.F.process_test_file(str(p), 20.0, 100.0) for p in paths]; t_parse = time.perf_counter() - t0
t0 = time.perf_counter(); _ = [h.F.process_test_file(str(files["E"][t]), 20.0, 100.0) for t in range(625)]; t_parse_E = time.perf_counter() - t0

h.preload()
XS, XH, lab2, L = h.build(); y = lab2.label.values; tr, te = h.split(y)
XSE, XHE, _ = h.map_matrix("E", L)
t_fit, t_pred, t_pred_E = [], [], []
for _ in range(7):
    t0 = time.perf_counter(); m = h.fit(XS[tr], XH[tr], y[tr]); t_fit.append(time.perf_counter() - t0)
    t0 = time.perf_counter(); h.proba(m, XS[te], XH[te]); t_pred.append(time.perf_counter() - t0)
    t0 = time.perf_counter(); h.proba(m, XSE, XHE); t_pred_E.append(time.perf_counter() - t0)
t0 = time.perf_counter()
Z = np.hstack([PCA(10, random_state=h.SEED).fit_transform(XS[tr]), PCA(10, random_state=h.SEED).fit_transform(XH[tr])])
h.rf().set_params(n_jobs=1).fit(Z, y[tr]); t_single = time.perf_counter() - t0

s = dict(parse_smooth_labelled_serial=t_parse, per_curve_ms=t_parse / len(paths) * 1e3, parse_smooth_mapE_serial=t_parse_E,
         fit_pca_rf_median=float(np.median(t_fit)), fit_list=[round(x, 3) for x in t_fit], fit_single_core=t_single,
         predict_test216_median=float(np.median(t_pred)), predict_mapE_median=float(np.median(t_pred_E)))
s["fit_plus_predict_mapE"] = s["fit_pca_rf_median"] + s["predict_mapE_median"]
s["end_to_end_with_serial_parsing"] = t_parse + s["fit_pca_rf_median"] + t_parse_E + s["predict_mapE_median"]
h.save("compute_time", dict(env=h.env(), machine=dict(processor=platform.processor(), cpu_count=os.cpu_count()), seconds=s,
                            article={"Table 3 compute time (s)": round(s["fit_plus_predict_mapE"], 1)}))
