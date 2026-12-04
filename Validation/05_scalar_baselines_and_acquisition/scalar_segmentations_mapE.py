"""Unsupervised segmentations of the evaluation map (map E) on the depth-averaged scalars.

Recomputes, on the depth-averaged hardness H of the 624 evaluation-map indents (test 256, the
failed indent, is absent from the table):
  * two-cluster k-means (classes ordered by mean H; WC = 1) -> column kmeans_class;
  * two-component Gaussian mixture (random_state 0) -> columns gmm_class and gmm_pWC
    (posterior of the higher-mean component);
  * two-component skew-normal mixture: assignment initialised from the Gaussian mixture,
    one skew-normal density fitted to each class by maximum likelihood, posterior from the
    weighted densities -> skewnorm_pWC, and each indent reassigned once to the component with
    the larger weighted density -> skewnorm_class;
  * three-cluster k-means on H (n_init 25, random_state 0): size of the intermediate cluster and
    the local WC area fraction of its indents;
  * three-component Gaussian mixture on standardised (H, E) (n_init 5, random_state 0): third
    cluster composition and share of the two-phase indents (WC area fraction 0.2 to 0.8);
  * share of indents with mixture posteriors in [0.1, 0.9] (inclusive bounds).
Each recomputed column is compared with the deposited column.

Inputs : Data/Map-E_per_indent_SEM_registration.csv (H_GPa, E_GPa, wc_fraction and the deposited
         kmeans_class, gmm_class, gmm_pWC, skewnorm_class, skewnorm_pWC, CNN_pWC columns).
Outputs: Outputs/Validation/05_scalar_baselines_and_acquisition/scalar_segmentations_mapE.json
         Outputs/Validation/05_scalar_baselines_and_acquisition/scalar_segmentations_mapE.csv
Article: Section 3.1 (skew-normal mixture), Section 4.1 and Figure 3 (k-means boundary about
         17.5 GPa; three-cluster intermediate group of about a quarter of the map, local WC
         area fraction 0.21 to 1.00, median 0.70), Figure 8a and Section 5 (third GMM cluster
         holds 41% of the two-phase indents), Supplementary Fig. 8 and Supplementary Section 5
         (GMM differs from k-means on 7 indents; 13 to 15% of mixture posteriors between 0.1 and
         0.9; third cluster WC fraction 0.14 to 1.00, median 0.65). The article reports 82 indents
         differing from the three-cluster k-means map, from the Figure 8a partition array, which is
         not deposited; the three-component GMM refitted here gives 83.
Environment: exact RF stack (scikit-learn 1.5.0, NumPy 1.26.4, SciPy); seeds fixed as stated.
"""
import time

import numpy as np
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from sklearn.mixture import GaussianMixture

from _helpers import OUT, registration, sorted_labels, write_json


def kmeans2(H, seed=0):
    return sorted_labels(KMeans(2, n_init=1, random_state=seed).fit(H.reshape(-1, 1)).labels_, H)


def gmm2(H, seed=0):
    g = GaussianMixture(2, random_state=seed).fit(H.reshape(-1, 1))
    p = g.predict_proba(H.reshape(-1, 1))[:, int(np.argmax(g.means_.ravel()))]
    return (p >= 0.5).astype(int), p


def skewnormal2(H, seed=0):
    """Two-component skew-normal mixture initialised from the Gaussian mixture."""
    z, _ = gmm2(H, seed)
    par0, par1 = stats.skewnorm.fit(H[z == 0]), stats.skewnorm.fit(H[z == 1])
    w1 = (z == 1).mean()
    d0 = (1 - w1) * stats.skewnorm.pdf(H, *par0)
    d1 = w1 * stats.skewnorm.pdf(H, *par1)
    return (d1 > d0).astype(int), d1 / (d0 + d1), dict(binder=list(par0), WC=list(par1), w_WC=w1)


def composition(mask, wc, two_phase):
    return dict(n=int(mask.sum()), fraction_of_map=float(mask.mean()),
                wc_fraction_min=float(wc[mask].min()), wc_fraction_max=float(wc[mask].max()),
                wc_fraction_median=float(np.median(wc[mask])),
                share_of_two_phase_indents=float(two_phase[mask].sum() / two_phase.sum()))


def main():
    t0 = time.time()
    F = registration()
    H, E, wc = F.H_GPa.to_numpy(float), F.E_GPa.to_numpy(float), F.wc_fraction.to_numpy(float)
    two_phase = (wc >= 0.2) & (wc <= 0.8)
    out = dict(n=len(F))

    km = kmeans2(H)
    gm, gp = gmm2(H)
    sk, sp, skpar = skewnormal2(H)
    c2 = np.sort(KMeans(2, n_init=1, random_state=0).fit(H.reshape(-1, 1)).cluster_centers_.ravel())
    out["deposited_columns"] = dict(
        kmeans_class_n_diff=int((km != F.kmeans_class).sum()),
        gmm_class_n_diff=int((gm != F.gmm_class).sum()),
        gmm_pWC_max_abs_diff=float(np.abs(gp - F.gmm_pWC).max()),
        skewnorm_class_n_diff=int((sk != F.skewnorm_class).sum()),
        skewnorm_pWC_max_abs_diff=float(np.abs(sp - F.skewnorm_pWC).max()))
    out["kmeans2"] = dict(centres_GPa=c2.tolist(), boundary_GPa=float(c2.mean()), n_WC=int(km.sum()))
    out["skew_normal_parameters_a_loc_scale"] = skpar
    out["n_indents_differing"] = dict(gmm2_vs_kmeans2=int((gm != km).sum()), skew_vs_kmeans2=int((sk != km).sum()),
                                      skew_vs_gmm2=int((sk != gm).sum()))
    between = lambda p: float(((p >= 0.1) & (p <= 0.9)).mean())  # inclusive: RF votes sit on 0.1 and 0.9
    out["share_posterior_between_0p1_0p9"] = dict(gmm2=between(gp), skew_normal=between(sp),
                                                  CNN_pWC_column=between(F.CNN_pWC.to_numpy(float)),
                                                  RF_pWC_column=between(F.RF_pWC.to_numpy(float)))

    km3 = KMeans(3, n_init=25, random_state=0).fit(H.reshape(-1, 1))
    k3 = sorted_labels(km3.labels_, H)
    c3 = np.sort(km3.cluster_centers_.ravel())
    out["kmeans3_H"] = dict(centres_GPa=c3.tolist(), boundaries_GPa=[(c3[0] + c3[1]) / 2, (c3[1] + c3[2]) / 2],
                            counts=np.bincount(k3).tolist(), intermediate=composition(k3 == 1, wc, two_phase))

    XY = np.c_[(H - H.mean()) / H.std(), (E - E.mean()) / E.std()]
    g3 = sorted_labels(GaussianMixture(3, random_state=0, n_init=5).fit(XY).predict(XY), H)
    out["gmm3_HE"] = dict(counts=np.bincount(g3).tolist(), intermediate=composition(g3 == 1, wc, two_phase),
                          n_differing_from_kmeans3_H=int((g3 != k3).sum()),
                          ARI_vs_kmeans3_H=float(adjusted_rand_score(g3, k3)))
    out["n_two_phase"] = int(two_phase.sum())
    out["runtime_s"] = time.time() - t0

    OUT.mkdir(parents=True, exist_ok=True)
    F.assign(kmeans_class_recomputed=km, gmm_class_recomputed=gm, gmm_pWC_recomputed=gp,
             skewnorm_class_recomputed=sk, skewnorm_pWC_recomputed=sp, kmeans3_H=k3, gmm3_HE=g3)[
        ["test", "grid_row", "grid_col", "H_GPa", "E_GPa", "wc_fraction", "kmeans_class_recomputed",
         "gmm_class_recomputed", "gmm_pWC_recomputed", "skewnorm_class_recomputed", "skewnorm_pWC_recomputed",
         "kmeans3_H", "gmm3_HE"]].to_csv(OUT / "scalar_segmentations_mapE.csv", index=False)
    write_json(out, "scalar_segmentations_mapE.json")

    print("deposited columns:", out["deposited_columns"])
    print(f"k-means boundary {out['kmeans2']['boundary_GPa']:.2f} GPa; differing indents {out['n_indents_differing']}")
    print("posteriors in [0.1, 0.9]:", {k: round(v, 3) for k, v in out["share_posterior_between_0p1_0p9"].items()})
    for k in ("kmeans3_H", "gmm3_HE"):
        c = out[k]["intermediate"]
        print(f"{k}: intermediate n {c['n']} ({100 * c['fraction_of_map']:.1f}% of map), WC fraction "
              f"{c['wc_fraction_min']:.2f}-{c['wc_fraction_max']:.2f}, median {c['wc_fraction_median']:.2f}, "
              f"{100 * c['share_of_two_phase_indents']:.0f}% of two-phase indents")
    print("GMM3 (H,E) vs k-means3 (H): differing", out["gmm3_HE"]["n_differing_from_kmeans3_H"])


if __name__ == "__main__":
    main()
