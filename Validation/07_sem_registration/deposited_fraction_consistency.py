"""Consistency of the deposited per-indent WC area fractions of map E with the
segmentation definition given in the Methods.

The deposited column wc_fraction of Data/Map-E_per_indent_SEM_registration.csv
is checked against the stated definition (Otsu segmentation of the Plane
micrograph, 1.6 um = 72 px square window, phase WC at >= 0.5):
  1. every deposited value is an integer count of WC pixels out of 72 x 72;
  2. a single affine lattice (offset, pitch, shear) is fitted to maximise the
     Pearson correlation between the Otsu window fractions and the deposited
     values, starting from the registered affine transform of
     sem_registration_mapE.py (coarse offset scan of +/- 60 px, then
     Nelder-Mead);
  3. the grey-level threshold is varied from 115 to 135 at this lattice;
  4. for each indent the smallest displacement from the fitted lattice at
     which the window contains exactly the deposited number of WC pixels is
     found (search +/- 45 px).
This shows how closely the deposited values follow the stated definition and
how large a per-indent position difference accounts for the remaining
deviation; it is not a registration, since it uses the deposited values.

Inputs (repository-relative)
  Data/SEM images/Plane/WC20Co_mapE_0.tif
  Data/Map-E_per_indent_SEM_registration.csv
  Outputs/Validation/07_sem_registration/sem_registration_mapE.json
      (run sem_registration_mapE.py first)

Output
  Outputs/Validation/07_sem_registration/deposited_fraction_consistency.json

Article location: Section 3.3 (Methods), "SEM registration and phase ground
truth" (Otsu segmentation, 1.6 um window, binary phase at 0.5).

Environment: exact RF stack (Python with NumPy 1.26.4, SciPy, Pillow, pandas).
"""
import json

import numpy as np
from scipy import optimize

from _helpers import (OUT, PLANE, WIN_PX, load_gray, load_registration_table,
                      otsu_threshold, pixel_size_um)


def window_field(mask, win=WIN_PX):
    """Number of True pixels in every win x win window, indexed by its top-left corner."""
    ii = np.pad(mask.astype(np.int64), ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    return ii[win:, win:] - ii[:-win, win:] - ii[win:, :-win] + ii[:-win, :-win]


def corners(par, gr, gc):
    """Top-left window corners for lattice parameters (x0, y0, a, b, c, d)."""
    x0, y0, a, b, c, d = par
    return x0 + a * gc + b * gr - WIN_PX / 2, y0 + c * gc + d * gr - WIN_PX / 2


def sample(field, par, gr, gc):
    x, y = corners(par, gr, gc)
    xi = np.clip(np.round(x).astype(int), 0, field.shape[1] - 1)
    yi = np.clip(np.round(y).astype(int), 0, field.shape[0] - 1)
    return field[yi, xi] / WIN_PX ** 2


def main():
    plane = load_gray(PLANE)
    px_um = 1.0 / pixel_size_um(PLANE)
    dep = load_registration_table()
    gr, gc = dep.grid_row.values.astype(float), dep.grid_col.values.astype(float)
    T, P = dep.wc_fraction.values, dep.sem_phase_WC.values
    o = {}

    # 1. integer pixel counts
    counts = T * WIN_PX ** 2
    o["deposited_counts"] = dict(max_deviation_from_integer=float(np.abs(counts - np.round(counts)).max()),
                                 window_pixels=WIN_PX ** 2)

    # 2. lattice maximising the correlation with the deposited values
    ot = otsu_threshold(plane)
    field = window_field(plane > ot)
    reg = json.load(open(OUT / "sem_registration_mapE.json"))["registered_affine"]
    a, b = reg["a"], reg["b"]
    start = np.array([a[2], b[2], a[0], a[1], b[0], b[1]])

    def neg_r(par):
        return -np.corrcoef(sample(field, par, gr, gc), T)[0, 1]

    best = (np.inf, None)
    for dx in range(-60, 61, 2):
        for dy in range(-60, 61, 2):
            p = start + np.array([dx, dy, 0, 0, 0, 0])
            v = neg_r(p)
            if v < best[0]:
                best = (v, p)
    res = optimize.minimize(neg_r, best[1], method="Nelder-Mead",
                            options=dict(xatol=0.02, fatol=1e-5, maxiter=6000))
    for _ in range(3):
        res = optimize.minimize(neg_r, res.x, method="Nelder-Mead",
                                options=dict(xatol=0.02, fatol=1e-5, maxiter=6000))
    par = res.x
    f = sample(field, par, gr, gc)
    d = np.abs(f - T)
    o["fitted_lattice"] = dict(
        otsu_threshold=ot, params_x0_y0_a_b_c_d_px=list(map(float, par)),
        offset_from_registered_um=float(np.hypot(par[0] - start[0], par[1] - start[1]) / px_um),
        pitch_um=[float(np.hypot(par[2], par[4]) / px_um), float(np.hypot(par[3], par[5]) / px_um)],
        pearson_r=float(np.corrcoef(f, T)[0, 1]), mean_abs_diff=float(d.mean()), max_abs_diff=float(d.max()),
        n_identical=int((d < 1e-9).sum()), phase_agreement=float(((f >= 0.5).astype(int) == P).mean()),
        mean_wc_fraction=float(f.mean()), deposited_mean_wc_fraction=float(T.mean()))

    # 3. threshold sweep at the fitted lattice
    sweep = {}
    for th in range(115, 136):
        ft = sample(window_field(plane > th), par, gr, gc)
        sweep[th] = dict(pearson_r=float(np.corrcoef(ft, T)[0, 1]), mean_abs_diff=float(np.abs(ft - T).mean()),
                         mean_wc_fraction=float(ft.mean()))
    o["threshold_sweep"] = sweep

    # 4. displacement needed for an exact pixel count
    cnt = np.round(counts).astype(int)
    x, y = corners(par, gr, gc)
    near = []
    R = 45
    for xc, yc, n in zip(np.round(x).astype(int), np.round(y).astype(int), cnt):
        y1, y2 = max(0, yc - R), min(field.shape[0], yc + R + 1)
        x1, x2 = max(0, xc - R), min(field.shape[1], xc + R + 1)
        hits = np.argwhere(field[y1:y2, x1:x2] == n)
        near.append(np.nan if len(hits) == 0 else
                    np.hypot(hits[:, 0] + y1 - yc, hits[:, 1] + x1 - xc).min() / px_um)
    near = np.array(near)
    o["exact_count_displacement"] = dict(
        found=int(np.isfinite(near).sum()), of=len(near), median_um=float(np.nanmedian(near)),
        p90_um=float(np.nanpercentile(near, 90)), max_um=float(np.nanmax(near)))

    with open(OUT / "deposited_fraction_consistency.json", "w") as fh:
        json.dump(o, fh, indent=1)
    print(json.dumps({k: v for k, v in o.items() if k != "threshold_sweep"}, indent=1))
    print("threshold with highest r:", max(sweep, key=lambda t: sweep[t]["pearson_r"]),
          " with lowest mean |diff|:", min(sweep, key=lambda t: sweep[t]["mean_abs_diff"]))


if __name__ == "__main__":
    main()
