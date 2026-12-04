# 06_fib_array: 5 x 5 FIB-sectioned array (KLA iNano)

Analyses of the 20 FIB-sectioned indents in `Data/FIB_array_5x5/` (Supplementary Section 13, Supplementary
Tables 7 and 8, Discussion). Run from any directory, for example
`python fib_section_depth_bands.py`. Results are written to `Outputs/Validation/06_fib_array/`.
Environment: the exact RF stack pinned in `requirements.txt` (Python 3.12, scikit-learn 1.5.0, NumPy 1.26.4), which is required by
`fib_rf_probability.py` to load the stored models.

| script | what it computes | article location | runtime |
|---|---|---|---|
| `fib_hardness_wc_correlations.py` | Spearman rho of H(20-50 nm), H(100-140 nm) and their ratio with the surface and sub-surface WC fractions; bootstrap intervals of the sub-surface minus surface correlation; number of indents whose majority phase differs between surface and section (9 of 20) | Suppl. Section 13, Suppl. Table 7 (rows 1-3) | 15 s |
| `fib_rf_probability.py` | WC probability of the stored PCA-Random Forest on the KLA curves and its correlation with the two fractions (rho = 0.29 and 0.17) | Suppl. Section 13, Suppl. Table 7 (last row) | 3 s |
| `fib_section_depth_bands.py` | Rebuilds `per_indent_WC_fraction_by_depth_band.csv` from the FIB images (edge tracing, Otsu segmentation of the face, depth bands, first WC/binder change) and checks it against the deposited file | Suppl. Section 13 (measurement of the cut faces), Suppl. Table 8 | 4 s |
| `fib_surface_wc_subgroup.py` | Within the 12 indents with surface WC fraction >= 0.75: rho of the deep/shallow hardness ratio with the WC fraction 0.25-1.0 um below (0.73, P = 0.007) and with the surface (-0.03); 5 vs 7 groups by depth of the first change to binder (median ratio 0.52 vs 0.74, Mann-Whitney P = 0.0025); window and cut-off sensitivity; Suppl. Table 8 | Suppl. Section 13, Suppl. Table 8; Discussion | 4 s |

`_helpers.py` holds the shared definitions (loading segment, contact depth hc = h - 0.75 P/S, hardness
windows, Index sheet, TIFF pixel size).

Notes
- The surface and sub-surface WC area fractions of the Index sheet (used in Supplementary Table 7) are taken as
  deposited; the depth-band fractions of Supplementary Table 8 are measured from the images by
  `fib_section_depth_bands.py`.
- Pixel sizes are read from the TIFF metadata: corte1 9.933, corte2 11.43, corte3 and corte4 9.831 nm/px.
