"""Definition of the depth-averaged hardness and modulus, and end-of-curve hardness.

(1) Recomputes, from the raw CSM curves of maps A-E, the mean hardness and mean reduced modulus
    over the loading segment from 40 nm contact depth to peak load, and compares them with the
    per-indent values reported by the instrument software (Results file) and, for the evaluation
    map, with the H_GPa and E_GPa columns of the per-indent table (E from E_r with
    E_tip = 1140 GPa, nu_tip = 0.07, nu = 0.3). The hardness is reproduced to numerical precision
    on all but a few abnormal curves (contact detected late or contact depth falling back below
    40 nm), which are listed in the output; the plain mean of the reduced-modulus column
    approaches the reported modulus to within about 1% but does not reproduce it exactly.
(2) ROC-AUC of the depth-averaged hardness and modulus against the registered SEM phase of the
    624 evaluation-map indents, and of several definitions of the hardness at the end of the
    curve, each with a paired DeLong test against the depth-averaged hardness and against the
    PCA-Random Forest WC probability.

Inputs : Data/Map-A ... Data/Map-E, Data/Results_2025-03-11,13h03m03s.txt,
         Data/Map-E_per_indent_SEM_registration.csv (H_GPa, E_GPa, RF_pWC, sem_phase_WC).
Outputs: Outputs/Validation/05_scalar_baselines_and_acquisition/depth_averaged_hardness.json
         Outputs/Validation/05_scalar_baselines_and_acquisition/depth_averaged_per_indent.csv
Article: Supplementary Section 6 (definition: mean CSM hardness from 40 nm contact depth to peak load),
         Section 4.5 and Supplementary Table 1 (ROC-AUC 0.918 for the depth-averaged hardness,
         0.883 for the modulus), Supplementary Section 4 (end-of-curve hardness ROC-AUC 0.91 to
         0.92, P < 1e-9 against the Random Forest).
Environment: exact RF stack (scikit-learn 1.5.0, NumPy 1.26.4); no random numbers are used.
"""
import time

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

from _helpers import (MAPS, OUT, depth_averaged, instrument_scalars, loading_segment, map_files,
                      read_raw, registration, sample_modulus, write_json)


def end_of_curve(df):
    """Alternative definitions of the hardness [GPa] at the end of the loading segment."""
    L = loading_segment(df)
    hc = L["Contact Depth"].to_numpy(float) * 1000
    H = L["Hardness"].to_numpy(float) / 1000
    return dict(H_last_point=H[-1], H_mean_last10_points=np.nanmean(H[-10:]),
                H_median_last20_points=np.nanmedian(H[-20:]), H_at_max_contact_depth=H[np.nanargmax(hc)],
                H_median_last10nm=np.nanmedian(H[hc >= np.nanmax(hc) - 10]))


def delong(y, scores):
    """Paired DeLong estimate of the ROC-AUCs and of their covariance (rows of `scores`)."""
    pos, neg = scores[:, y == 1], scores[:, y == 0]
    v10 = np.empty_like(pos)
    v01 = np.empty_like(neg)
    for r in range(len(scores)):
        d = pos[r][:, None] - neg[r][None, :]
        psi = (d > 0) + 0.5 * (d == 0)
        v10[r], v01[r] = psi.mean(1), psi.mean(0)
    return v10.mean(1), np.cov(v10) / pos.shape[1] + np.cov(v01) / neg.shape[1]


def delong_p(auc, S, a, b):
    z = (auc[a] - auc[b]) / np.sqrt(S[a, a] + S[b, b] - 2 * S[a, b])
    return float(2 * stats.norm.sf(abs(z)))


def main():
    t0 = time.time()
    rows = []
    for m in MAPS:
        for t, p in map_files(m):
            df, _ = read_raw(p)
            h, er = depth_averaged(df)
            r = dict(map=m, test=t, H40_GPa=h, Er40_GPa=er)
            if m == "E":
                r.update(end_of_curve(df))
            rows.append(r)
    D = pd.DataFrame(rows).merge(instrument_scalars().rename(
        columns={"H_GPa": "H_instr", "Er_GPa": "Er_instr", "E_GPa": "E_instr"}), on=["map", "test"], how="left")
    OUT.mkdir(parents=True, exist_ok=True)
    D.to_csv(OUT / "depth_averaged_per_indent.csv", index=False)

    out = {"definition": "mean CSM hardness and reduced modulus, loading segment, contact depth >= 40 nm"}
    agree = {}
    for m, g in D.groupby("map"):
        dH = (g.H40_GPa - g.H_instr).abs()
        rel_E = ((g.Er40_GPa - g.Er_instr) / g.Er_instr).abs()
        agree[m] = dict(n=len(g), H_absdiff_median_GPa=float(dH.median()), H_absdiff_max_GPa=float(dH.max()),
                        H_n_identical=int((dH < 1e-6).sum()),
                        H_tests_not_identical=g.test[~(dH < 1e-6)].tolist(),
                        Er_reldiff_median=float(rel_E.median()), Er_reldiff_p95=float(rel_E.quantile(0.95)))
    out["recomputed_vs_instrument_Results_file"] = agree

    F = registration().merge(D[D["map"] == "E"].drop(columns="map"), on="test", how="left")
    y = F.sem_phase_WC.to_numpy(int)
    out["mapE_columns_vs_recomputed"] = dict(
        n=len(F), H_absdiff_max_GPa=float((F.H_GPa - F.H40_GPa).abs().max()),
        H_absdiff_median_GPa=float((F.H_GPa - F.H40_GPa).abs().median()),
        H_vs_instrument_absdiff_max_GPa=float((F.H_GPa - F.H_instr).abs().max()),
        E_vs_instrument_absdiff_max_GPa=float((F.E_GPa - F.E_instr).abs().max()),
        E_from_recomputed_Er_reldiff_median=float(((sample_modulus(F.Er40_GPa) - F.E_GPa) / F.E_GPa).abs().median()))

    end_defs = ["H_last_point", "H_mean_last10_points", "H_median_last20_points",
                "H_at_max_contact_depth", "H_median_last10nm"]
    auc = {k: float(roc_auc_score(y, F[k])) for k in ["H_GPa", "H40_GPa", "E_GPa"] + end_defs}
    out["mapE_roc_auc_vs_SEM"] = dict(n=len(F), n_WC=int(y.sum()), auc=auc)
    names = ["H_GPa", "RF_pWC"] + end_defs
    a, S = delong(y, F[names].to_numpy(float).T)
    out["delong_P"] = {"H_GPa_vs_RF": delong_p(a, S, 0, 1)}
    for i, k in enumerate(end_defs, start=2):
        out["delong_P"][k] = dict(vs_depth_averaged_H=delong_p(a, S, i, 0), vs_RF=delong_p(a, S, i, 1))
    out["end_of_curve_auc_range"] = [min(auc[k] for k in end_defs), max(auc[k] for k in end_defs)]
    out["runtime_s"] = time.time() - t0
    write_json(out, "depth_averaged_hardness.json")

    for m, s in agree.items():
        print(f"map {m}: recomputed vs instrument H  median |d| {s['H_absdiff_median_GPa']:.2e}  "
              f"max {s['H_absdiff_max_GPa']:.4f} GPa  ({s['H_n_identical']}/{s['n']} identical); "
              f"E_r median relative difference {100 * s['Er_reldiff_median']:.2f}%")
    print("map E columns:", {k: f"{v:.2e}" for k, v in out["mapE_columns_vs_recomputed"].items() if k != "n"})
    for k, v in auc.items():
        print(f"ROC-AUC {k:26s} {v:.4f}")
    print("DeLong P:", out["delong_P"])
    print(f"runtime {out['runtime_s']:.0f} s")


if __name__ == "__main__":
    main()
