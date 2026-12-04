# 05 Scalar baselines and acquisition parameters

Scripts that recompute the acquisition parameters of maps A-E from the raw CSM files, the
definition of the depth-averaged hardness, and the scalar (k-means, Gaussian mixture,
skew-normal mixture, logistic) segmentations of the evaluation map. Inputs are read from `Data/`
only; results are written to `Outputs/Validation/05_scalar_baselines_and_acquisition/`.

Environment: exact RF stack (scikit-learn 1.5.0, NumPy 1.26.4). Run from this folder, e.g.
`python acquisition_parameters.py`.

| Script | What it computes | Article location | Runtime |
|---|---|---|---|
| `acquisition_parameters.py` | Grid step (lattice fit to stage positions), displacement rate, loading duration, peak displacement, maximum contact depth, CSM amplitude before contact and during loading, temperature drift, spacing-to-depth ratio, per map | Section 2; Supplementary Sections 7, 8 and 11 | ~30 s |
| `depth_averaged_hardness.py` | Mean CSM hardness and reduced modulus from 40 nm contact depth to peak load, compared with the instrument values; ROC-AUC against the SEM phase of the depth-averaged hardness and modulus and of end-of-curve hardness definitions, with paired DeLong tests | Methods 3.1 (definition); Supplementary Section 6 (10 nm windows, end-of-curve hardness); Section 4.5; Supplementary Table 1; Supplementary Section 4 | ~30-90 s |
| `scalar_segmentations_mapE.py` | k-means, two-component GMM and skew-normal classes and posteriors of map E (deposited columns `kmeans_class`, `gmm_class`, `gmm_pWC`, `skewnorm_class`, `skewnorm_pWC`); three-cluster k-means and three-component GMM (H, E) intermediate clusters | Figure 3; Figure 8a; Section 5; Supplementary Fig. 8; Supplementary Section 5 | ~1 s |
| `scalar_baselines_table3.py` | Clean-phase accuracy on the labelled set, SEM ROC-AUC (continuous and discrete), ARI over 20 seeds, fit times, k-means agreement on the clear-phase indents | Table 3; Section 4.5; Discussion (Section 5); Supplementary Table 1 | ~5 s |

`_helpers.py` holds the raw-file reader and the shared definitions (loading segment, 40 nm
lower bound, modulus conversion with E_tip = 1140 GPa, nu_tip = 0.07, nu = 0.3).

Notes
- Compute times in `scalar_baselines_table3.json` depend on the machine.
- The depth-averaged hardness is reproduced from the raw curves to numerical precision on all but
  17 of the 3125 indents (abnormal curves, listed in `depth_averaged_hardness.json`); on map E only
  test 159 differs (by 0.045 GPa), which leaves the ROC-AUC unchanged. The plain mean of the
  reduced-modulus column reproduces the reported modulus to within about 1% only; the deposited
  `E_GPa` column is the instrument value converted to the sample modulus.
- The three-component GMM on (H, E) refitted here differs from the three-cluster k-means map on
  83 indents; the article reports 82, from the partition array drawn in Figure 8a, which is not
  deposited.
- Shares of mixture posteriors "between 0.1 and 0.9" use inclusive bounds, [0.1, 0.9].
