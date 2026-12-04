# 07 SEM registration of map E

Independent implementation of the registration of the map E micrograph to the
25 x 25 indent grid described in Methods Section 3.3 ("SEM registration and phase
ground truth"), and a check of the deposited per-indent WC area fractions
against the stated segmentation definition. Run from any directory with the
RF environment (`requirements.txt`), `sem_registration_mapE.py` first.

| script | what it computes | article location | runtime |
|---|---|---|---|
| `sem_registration_mapE.py` | Black-hat isolation of the test-number overlay, affine lattice fit, NCC refinement to the residual impressions (with random-shift control), affine fit to the refined positions, Otsu segmentation, WC area fraction in 72 px (1.6 um) windows and phase at 0.5; comparison with the deposited `wc_fraction` and `sem_phase_WC` | Section 3.3 (Methods), "SEM registration and phase ground truth" | about 20 s |
| `deposited_fraction_consistency.py` | Checks that the deposited `wc_fraction` values are WC pixel counts in 72 x 72 px windows of the Otsu mask; lattice of best agreement, threshold sweep 115 to 135, displacement needed for an exact count | Section 3.3 (Methods), "SEM registration and phase ground truth" | about 10 s |
| `_helpers.py` | Shared loading, pixel size, Otsu threshold and window-fraction functions | | |

Outputs are written to `Outputs/Validation/07_sem_registration/`:
`registered_positions_mapE.csv` (overlay, NCC-refined and registered pixel
positions in the Plane micrograph, per-site `wc_fraction`, `sem_phase_WC` and
the deposited values), `sem_registration_mapE.json` (affine transforms,
residuals, NCC controls, Otsu threshold, binder area fraction, agreement) and
`deposited_fraction_consistency.json`.

Main results (Plane micrograph, 22.16 nm per pixel, 3072 x 2304 px):

| quantity | value |
|---|---|
| Otsu threshold (whole frame) | 125 |
| binder area fraction, whole frame / mapped area | 0.355 / 0.350 |
| overlay lattice: sites located, median affine residual | 625, 0.05 um |
| NCC: template contrast before / after / random shifts (max) | 1.77 / 5.47 / 1.32 |
| registered affine (single pass): pitch, rotation, median residual | 1.984 x 1.979 um, 0.25 deg, 0.43 um |
| registered affine after repeated NCC refinement passes (2 and 3): pitch | 1.971 x 1.958 um |
| agreement with deposited `wc_fraction` (624 indents) | r = 0.954, mean abs. diff. 0.051, max abs. diff. 0.33 |
| agreement with deposited `sem_phase_WC` | 93.9% (38 of 624 differ) |
| mean WC area fraction, this implementation / deposited | 0.661 / 0.661 |
| deposited values as integer counts of 5184 px | yes (deviation < 1e-12) |
| best-agreement lattice: r, phase agreement, offset from registered lattice | 0.978, 96.2%, 0.13 um |
| displacement for an exact pixel count: median / 90th percentile | 0.11 / 0.27 um |

The deposited per-indent values are not reproduced value for value: they
follow the stated definition (Otsu threshold 125, 72 px window, phase at 0.5)
and are matched exactly by windows displaced by a median of 0.11 um from the
lattice of best agreement, which is within the uncertainty of the registered
positions.
