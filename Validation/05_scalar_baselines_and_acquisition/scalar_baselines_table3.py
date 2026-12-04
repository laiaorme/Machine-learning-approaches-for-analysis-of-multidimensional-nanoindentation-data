"""Metrics of the scalar baselines in Table 3 (k-means, GMM, skew-normal mixture, logistic H-E).

For each scalar method computes:
  * clean-phase accuracy on the 1078 labelled curves of maps A-D, refitting each unsupervised
    method on the instrument depth-averaged hardness of the labelled set, and for the logistic
    regression on standardised (H, E) the 5-fold stratified cross-validated accuracy;
  * ROC-AUC against the registered SEM phase of the 624 evaluation-map indents, on the continuous
    quantity underlying each assignment (H for k-means, the posteriors for the mixtures, the
    out-of-fold probability for the logistic regression) and on the discrete assignments;
  * robustness: the smallest adjusted Rand index between the evaluation-map partitions obtained
    with random seeds 0 to 19 (one initialisation each);
  * computation time of one fit (median of repeated fits; depends on the machine);
  * phase agreement and balanced agreement of k-means with the SEM phase on the clear-phase
    indents (WC area fraction < 0.2 or > 0.8).

Inputs : Data/training_labels.xlsx, Data/Results_2025-03-11,13h03m03s.txt,
         Data/Map-E_per_indent_SEM_registration.csv.
Outputs: Outputs/Validation/05_scalar_baselines_and_acquisition/scalar_baselines_table3.json
Article: Table 3 (rows k-means, GMM (2), Skew-normal, Logistic (H, E): clean-phase accuracy about
         100%, SEM AUC 0.92, about 0.82 for the discrete assignments, ARI 1.00, compute times
         about 3, 5, 25 and 3 ms), Discussion, Section 5 (k-means 93% on the clear-phase indents),
         Supplementary Table 1 (logistic (H, E) out-of-fold ROC-AUC 0.916; k-means phase
         agreement 93.4%, balanced 96.2%).
Environment: exact RF stack (scikit-learn 1.5.0, NumPy 1.26.4, SciPy); seeds as stated.
"""
import time

import numpy as np
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score, balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from _helpers import labelled_set, registration, write_json
from scalar_segmentations_mapE import gmm2, kmeans2, skewnormal2


def standardise(X, ref=None):
    ref = X if ref is None else ref
    return (X - ref.mean(0)) / ref.std(0)


def logistic_oof(X, y, seed=0):
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    return cross_val_predict(LogisticRegression(max_iter=1000), X, y, cv=cv, method="predict_proba")[:, 1]


def min_pairwise_ari(parts):
    return float(min(adjusted_rand_score(parts[i], parts[j]) for i in range(len(parts)) for j in range(i)))


def median_ms(f, n):
    ts = []
    for _ in range(n):
        t = time.perf_counter()
        f()
        ts.append(time.perf_counter() - t)
    return float(np.median(ts) * 1000)


def main():
    t0 = time.time()
    out = {}

    # labelled set of maps A-D
    L = labelled_set()
    HL, yl = L.H_GPa.to_numpy(float), L.label.to_numpy(int)
    XL = standardise(L[["H_GPa", "E_GPa"]].to_numpy(float))
    out["labelled_set"] = dict(
        n=len(L), n_WC=int(yl.sum()), n_missing_scalars=int(L.H_GPa.isna().sum()),
        accuracy=dict(kmeans=float((kmeans2(HL) == yl).mean()), gmm2=float((gmm2(HL)[0] == yl).mean()),
                      skew_normal=float((skewnormal2(HL)[0] == yl).mean()),
                      logistic_HE_cv5=float(((logistic_oof(XL, yl) >= 0.5).astype(int) == yl).mean())))

    # evaluation map
    F = registration()
    H, y, wc = F.H_GPa.to_numpy(float), F.sem_phase_WC.to_numpy(int), F.wc_fraction.to_numpy(float)
    XE = standardise(F[["H_GPa", "E_GPa"]].to_numpy(float))
    km = kmeans2(H)
    gm, gp = gmm2(H)
    sk, sp, _ = skewnormal2(H)
    oof = logistic_oof(XE, y)
    auc = lambda s: float(roc_auc_score(y, s))
    out["sem_auc_continuous"] = dict(kmeans_H=auc(H), gmm2_posterior=auc(gp), skew_normal_posterior=auc(sp),
                                     logistic_HE_oof=auc(oof))
    out["sem_auc_discrete"] = dict(kmeans=auc(km), gmm2=auc(gm), skew_normal=auc(sk))

    seeds = range(20)
    out["ARI_min_over_20_seeds"] = dict(kmeans=min_pairwise_ari([kmeans2(H, s) for s in seeds]),
                                        gmm2=min_pairwise_ari([gmm2(H, s)[0] for s in seeds]),
                                        skew_normal=min_pairwise_ari([skewnormal2(H, s)[0] for s in seeds]))

    X1 = H.reshape(-1, 1)
    out["compute_time_ms"] = dict(
        kmeans=median_ms(lambda: KMeans(2, n_init=1, random_state=0).fit(X1), 50),
        gmm2=median_ms(lambda: gmm2(H), 50), skew_normal=median_ms(lambda: skewnormal2(H), 10),
        logistic_HE=median_ms(lambda: LogisticRegression(max_iter=1000).fit(XE, y), 50))

    clear = (wc < 0.2) | (wc > 0.8)
    out["clear_phase"] = dict(n=int(clear.sum()), n_WC=int(y[clear].sum()),
                              kmeans_agreement=float((km[clear] == y[clear]).mean()),
                              kmeans_balanced=float(balanced_accuracy_score(y[clear], km[clear])))
    out["runtime_s"] = time.time() - t0
    write_json(out, "scalar_baselines_table3.json")

    r = lambda d, f: {k: round(v, f) for k, v in d.items()}
    print("labelled-set accuracy:", r(out["labelled_set"]["accuracy"], 4), "n", len(L))
    print("SEM AUC continuous:", r(out["sem_auc_continuous"], 4))
    print("SEM AUC discrete:  ", r(out["sem_auc_discrete"], 4))
    print("ARI min, 20 seeds: ", r(out["ARI_min_over_20_seeds"], 3))
    print("compute time (ms): ", r(out["compute_time_ms"], 1))
    print("clear-phase k-means:", r(out["clear_phase"], 4))
    print(f"runtime {out['runtime_s']:.0f} s")


if __name__ == "__main__":
    main()
