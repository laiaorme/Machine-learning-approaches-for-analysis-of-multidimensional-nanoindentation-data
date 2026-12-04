"""Uncertainty-based filter of the CNN map E output and its stability.

Applies the filter of the main text (predictive entropy and mean entropy below 0.3, mutual
information below 0.001, entropies in nats) to the seed-0 run of 35 Monte Carlo dropout passes:
retained count and share, assigned phases, composition of the retained set, clear-phase agreement
with the registered SEM phase with and without the filter (95% intervals from 5000 bootstrap
resamples of the clear-phase indents). Reports the distribution of the mutual information
(median, percentile of 0.001, Spearman correlation with the predictive entropy), the stability of
the retained set over 50 seeds (count, pairwise status change, Jaccard index), the relative noise
of the mutual information near the threshold, the large-T (5000 passes) reference, and the
dependence of the retained count on the number of passes T (10 runs per T, seeds 1000 to 1009).
Also the mean and standard deviation of the smoothed hardness at 100 nm contact depth of the
retained indents assigned to WC and to binder, with the curve processing of
Pipelines/CNN/03_ResNet_testing/postprocessing/mean_tendencies.py.

Inputs:  Outputs/Validation/04_cnn_stored_model/cache/mc_seeds.npz (s03), cached features (s01),
         Data/Map-E_per_indent_SEM_registration.csv, Outputs/CNN/map_E_predictions/filter_stability.json
Outputs: Outputs/Validation/04_cnn_stored_model/filter_stability.json,
         Outputs/Validation/04_cnn_stored_model/s04_uncertainty_filter.json
Article: Methods Section 3.2.1 (uncertainty-based filtering, 57th percentile, Spearman 0.99);
         Supplementary Section 2 (356 of 624, 190 WC and 166 binder, p_max >= 0.997, 39% clear, 93.8% -> 95.7%);
         Supplementary Section 10 (93.8% [90.5, 96.7] -> 95.7% [92.0, 98.6], 352 +/- 4 over 50 runs, about 5% change status,
         relative noise 60 to 70%, median 4.0e-4,
         Supplementary Fig. 2c: binder 9.73 +/- 3.42 GPa, WC 22.27 +/- 3.79 GPa at 100 nm; large T: median about 6e-4 and 54% retained;
         transition share 61% in both the retained and the rejected set of the seed-0 run).
Environment: CNN stack (CPU).
"""
import json
import sys

import numpy as np
from scipy.stats import spearmanr

from _helpers import CACHE, CNN_OUT, DATA, OUT, ROOT, device, fc_params, load_model, mapE_features, mc_dropout, sem_table

sys.path.insert(0, str(ROOT / "Pipelines" / "CNN" / "03_ResNet_testing" / "postprocessing"))
from mean_tendencies import read_femto_txt, smooth_series  # noqa: E402

e = np.load(CACHE / "mc_seeds.npz")
tests = e["tests"]
F = sem_table(tests)
y, wc, H, cl = F.sem_phase_WC.values.astype(int), F.wc_fraction.values, F.H_GPa.values, F.clear.values

keep = lambda Hm, mH, MI, ent=.3, mi=1e-3: (Hm < ent) & (mH < ent) & (MI < mi)
R = keep(e["H_mean"], e["mean_H"], e["MI"])          # (50 seeds, 624)
S = R.shape[0]
p, MI0, H0, mH0 = e["p1"][0], e["MI"][0], e["H_mean"][0], e["mean_H"][0]
q = (p >= .5).astype(int)
r0 = R[0]

o = dict(n=int(len(tests)))
o["seed0"] = dict(retained=int(r0.sum()), frac=float(r0.mean()), n_WC=int(q[r0].sum()), n_binder=int((1 - q[r0]).sum()),
                  min_pmax=float(np.maximum(p, 1 - p)[r0].min()), max_Hmean=float(H0[r0].max()),
                  n_entropy_lt_0p3=int(((H0 < .3) & (mH0 < .3)).sum()), n_MI_lt_0p001=int((MI0 < 1e-3).sum()),
                  n_entropy_ge_0p3_MI_lt_0p001=int(((H0 >= .3) & (MI0 < 1e-3)).sum()),
                  frac_clear_retained=float(cl[r0].mean()), frac_clear_all=float(cl.mean()),
                  frac_transition_retained=float((~cl)[r0].mean()), frac_transition_rejected=float((~cl)[~r0].mean()))
o["MI_distribution_seed0"] = dict(median=float(np.median(MI0)), percentile_of_0p001=float((MI0 < 1e-3).mean()),
                                  spearman_MI_Hmean=float(spearmanr(MI0, H0).statistic))

# stability over 50 seeds (as in the deposited filter_stability.json)
st = dict(jaccard=float(np.mean([(R[i] & R[j]).sum() / (R[i] | R[j]).sum() for i in range(S) for j in range(i + 1, S)])),
          pairwise_flip=float(np.mean([(R[i] != R[j]).mean() for i in range(S) for j in range(i + 1, S)])),
          count_mean=float(R.sum(1).mean()), count_sd=float(R.sum(1).std(ddof=1)))
rng = np.random.default_rng(0)


def ci(mask):
    i0 = np.where(mask & cl)[0]
    v = [(q[j] == y[j]).mean() for j in (rng.choice(i0, len(i0)) for _ in range(5000))]
    return [float((q[i0] == y[i0]).mean())] + np.percentile(v, [2.5, 97.5]).tolist() + [int(len(i0))]


st["clear_agree_CI"] = {"none": ci(np.ones(len(y), bool)), "H0.3_MI0.001": ci(r0)}
for mt in (5e-4, 2e-3, 5e-3, 1e-2):
    st["clear_agree_CI"][f"H0.3_MI{mt}"] = ci(keep(H0, mH0, MI0, mi=mt))
st["retained_comp"] = dict(frac_SEM_WC=float(y[r0].mean()), frac_SEM_WC_all=float(y.mean()), frac_clear=float(cl[r0].mean()),
                           agree_all=float((q == y)[r0].mean()), agree_all_nofilter=float((q == y).mean()),
                           pred_binder_SEM_WC=float(y[r0 & (q == 0)].mean()), pred_WC_SEM_WC=float(y[r0 & (q == 1)].mean()),
                           pred_binder_SEM_WC_nofilter=float(y[q == 0].mean()), pred_WC_SEM_WC_nofilter=float(y[q == 1].mean()),
                           H_pred_binder=float(H[r0 & (q == 0)].mean()), H_pred_WC=float(H[r0 & (q == 1)].mean()))

# number of passes T: 10 runs each, seeds 1000-1009
dev = device()
model = load_model(dev)
w, b = fc_params(model)
z, tz, _ = mapE_features(model, dev, "direct")
assert (tz == tests).all()
near = (e["inf_MI"] > 3e-4) & (e["inf_MI"] < 3e-3)
st["T_scaling"] = {}
for T in (10, 35, 100, 350, 1000):
    Sx = [mc_dropout(z, w, b, T, 1000 + s) for s in range(10)]
    MI = np.array([s["MI"] for s in Sx])
    Rr = keep(np.array([s["H_mean"] for s in Sx]), np.array([s["mean_H"] for s in Sx]), MI)
    st["T_scaling"][T] = dict(retained_mean=float(Rr.sum(1).mean()), retained_sd=float(Rr.sum(1).std(ddof=1)),
                              rel_sd_MI_near=float(np.median(MI.std(0, ddof=1)[near] / MI.mean(0)[near])),
                              jaccard=float(np.mean([(Rr[i] & Rr[j]).sum() / (Rr[i] | Rr[j]).sum() for i in range(10) for j in range(i + 1, 10)])),
                              median_MI=float(np.median(MI)))
json.dump(st, open(OUT / "filter_stability.json", "w"), indent=1)

o["over_50_seeds"] = dict(count_mean=st["count_mean"], count_sd=st["count_sd"], count_min=int(R.sum(1).min()), count_max=int(R.sum(1).max()),
                          pairwise_status_change=st["pairwise_flip"],
                          rel_sd_MI_near_threshold=float(np.median(e["MI"].std(0, ddof=1)[near] / e["MI"].mean(0)[near])), n_near=int(near.sum()))
o["large_T_5000"] = dict(median_MI=float(np.median(e["inf_MI"])),
                         retained=int(keep(e["inf_H_mean"], e["inf_mean_H"], e["inf_MI"]).sum()),
                         retained_frac=float(keep(e["inf_H_mean"], e["inf_mean_H"], e["inf_MI"]).mean()))
o["clear_agree_CI"] = st["clear_agree_CI"]

# Supplementary Fig. 2c: smoothed hardness at 100 nm of the retained indents (seed 0)
files = {int(f.stem.rsplit("_", 1)[-1]): f for f in (DATA / "Map-E").glob("*.txt")}


def h100(t):
    d = read_femto_txt(files[int(t)])
    dn, h = d["Contact Depth"].to_numpy(float) * 1000, d["Hardness"].to_numpy(float) / 1000
    k = np.isfinite(dn) & np.isfinite(h)
    dn, h = dn[k], h[k]
    if k.sum() < 6:
        return np.nan
    hs = np.asarray(smooth_series(h))
    m = (dn >= 20) & (dn <= 100)
    return np.interp(100.0, dn[m], hs[m]) if m.sum() >= 6 else np.nan


H100 = np.array([h100(t) if r0[i] else np.nan for i, t in enumerate(tests)])
wcH, biH = H100[r0 & (q == 1)], H100[r0 & (q == 0)]
o["figS2c_H100_retained"] = dict(WC_mean=float(np.nanmean(wcH)), WC_sd=float(np.nanstd(wcH)), n_WC=int(np.isfinite(wcH).sum()),
                                 binder_mean=float(np.nanmean(biH)), binder_sd=float(np.nanstd(biH)), n_binder=int(np.isfinite(biH).sum()))

dep = json.load(open(CNN_OUT / "map_E_predictions" / "filter_stability.json"))


def diff(a, b_):
    if isinstance(a, dict):
        return max(diff(a[k], b_[str(k)] if str(k) in b_ else b_[k]) for k in a)
    if isinstance(a, list):
        return max(diff(x, z_) for x, z_ in zip(a, b_))
    return abs(float(a) - float(b_))


o["max_abs_diff_vs_deposited_filter_stability"] = diff(st, dep)
json.dump(o, open(OUT / "s04_uncertainty_filter.json", "w"), indent=1)
print(json.dumps(o, indent=1))
