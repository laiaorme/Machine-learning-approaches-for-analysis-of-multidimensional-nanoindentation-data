"""Registration of the map E SEM micrograph to the 25 x 25 indent grid and
per-indent WC area fraction / surface phase.

This is an independent implementation of the registration described in the
Methods ("SEM registration and phase ground truth"). It does not read the
deposited wc_fraction values at any stage; they are used only for the final
comparison.

Steps
  1. Test-number overlay (Labeled/Map_E.png, the Plane micrograph flipped
     vertically and rescaled): the dark digit strokes are isolated by
     morphological black-hat filtering (25 x 25 px structuring element), the
     digit centre is located at every lattice site, and a global affine
     transform grid index -> overlay pixel is fitted by least squares
     (sites with residual above the 80th percentile excluded, 4 passes).
  2. The affine lattice is mapped into the Plane micrograph
     (Plane/WC20Co_mapE_0.tif, 22.16 nm/px from the TIFF header).
  3. Each position is refined to the residual Berkovich impression by
     normalised cross-correlation (search radius 27 px = 0.6 um) on the
     high-pass image (Gaussian sigma 30 px subtracted) against an averaged
     impression template (81 x 81 px, 3 iterations). The template contrast is
     compared with that of 20 random shifts of the same magnitude (seed 0).
  4. A second affine transform is fitted to the refined positions (sites with
     residual above the 90th percentile excluded, 4 passes); its predictions
     are the registered indent positions.
  5. The micrograph is segmented by an Otsu threshold on the whole frame
     (WC = grey level above the threshold); the WC area fraction is sampled in
     a 72 x 72 px (1.6 um) window centred on each registered position and the
     surface phase is WC if the fraction is >= 0.5.

Inputs (repository-relative)
  Data/SEM images/Plane/WC20Co_mapE_0.tif
  Data/SEM images/Labeled/Map_E.png
  Data/Map-E_per_indent_SEM_registration.csv   (comparison only)

Outputs (Outputs/Validation/07_sem_registration/)
  registered_positions_mapE.csv   per-site overlay, NCC-refined and registered
                                  pixel positions, wc_fraction, sem_phase_WC,
                                  and the deposited values for the 624 indents
  sem_registration_mapE.json      affine transforms, residuals, NCC controls,
                                  Otsu threshold, binder area fraction and the
                                  agreement with the deposited columns

Article location: Section 3.3 (Methods), "SEM registration and phase ground
truth" (median residual of the affine fit, binder area fraction 0.36,
1.6 um window, phase at 0.5).

Environment: exact RF stack (Python with NumPy 1.26.4, SciPy, Pillow, pandas).
"""
import json

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy.signal import fftconvolve

from _helpers import (LABELED, N_GRID, OUT, PITCH_UM, PLANE, WIN_PX, grid_index,
                      load_gray, load_registration_table, otsu_threshold,
                      pixel_size_um, window_fraction)

# Approximate positions (overlay pixels, full resolution) of tests 0, 24 and
# 600, used only to start the iterative lattice search of step 1.
TEST0_XY = (786.0, 3810.0)
TEST24_X = 4455.0
TEST600_Y = 144.0
BLACKHAT_SIZE = 25
NCC_HALF = 40        # template half-width (px)
NCC_SEARCH = 27      # search radius (px)
HIGHPASS_SIGMA = 30


# ------------------------------------------------------------------ step 1
def overlay_band(lab):
    """Rows of the overlay image that contain the micrograph (non-black)."""
    rows = np.where(lab.mean(1) > 20)[0]
    return rows[0], rows[-1]


def digit_centres(bh, x0, y0, px, py):
    """Centre of the digit strokes at each lattice site (row r drawn upwards)."""
    out = []
    h, w = bh.shape
    hbw, hbh = int(0.5 * px), int(0.25 * py)
    for r in range(N_GRID):
        for c in range(N_GRID):
            xc, yc = x0 + px * c, y0 - py * r
            x1, x2, y1, y2 = int(xc - hbw), int(xc + hbw), int(yc - hbh), int(yc + hbh)
            if x1 < 0 or y1 < 0 or x2 >= w or y2 >= h:
                out.append((r, c, np.nan, np.nan))
                continue
            b = bh[y1:y2, x1:x2]
            m = b > np.percentile(b, 92)
            ys, xs = np.where(m)
            if len(xs) < 20:
                out.append((r, c, np.nan, np.nan))
                continue
            prof = (b * m).sum(1)
            yb = np.sum(np.arange(len(prof)) * prof) / prof.sum()
            band = np.abs(ys - yb) < 25          # the digits are one text line
            out.append((r, c, (xs[band].min() + xs[band].max()) / 2 + x1,
                        (ys[band].min() + ys[band].max()) / 2 + y1))
    return np.array(out, float)


def fit_affine(design, x, y, keep_pct, passes):
    """Least-squares affine fit with iterative exclusion of the largest residuals."""
    cx, *_ = np.linalg.lstsq(design, x, rcond=None)
    cy, *_ = np.linalg.lstsq(design, y, rcond=None)
    for _ in range(passes):
        res = np.hypot(design @ cx - x, design @ cy - y)
        keep = res < np.percentile(res, keep_pct)
        cx, *_ = np.linalg.lstsq(design[keep], x[keep], rcond=None)
        cy, *_ = np.linalg.lstsq(design[keep], y[keep], rcond=None)
    return cx, cy, np.hypot(design @ cx - x, design @ cy - y)


def register_overlay(band, top):
    bh = ndi.grey_closing(band, size=(BLACKHAT_SIZE, BLACKHAT_SIZE)) - band
    x0, y0 = TEST0_XY[0], TEST0_XY[1] - top      # band coordinates
    px = (TEST24_X - x0) / (N_GRID - 1)
    py = (TEST0_XY[1] - TEST600_Y) / (N_GRID - 1)
    for _ in range(4):
        sites = digit_centres(bh, x0, y0, px, py)
        ok = np.isfinite(sites[:, 2])
        design = np.c_[sites[ok, 1], sites[ok, 0], np.ones(ok.sum())]   # col, row, 1
        cx, *_ = np.linalg.lstsq(design, sites[ok, 2], rcond=None)
        cy, *_ = np.linalg.lstsq(design, sites[ok, 3], rcond=None)
        res = np.hypot(design @ cx - sites[ok, 2], design @ cy - sites[ok, 3])
        keep = res < np.percentile(res, 80)
        cx, *_ = np.linalg.lstsq(design[keep], sites[ok, 2][keep], rcond=None)
        cy, *_ = np.linalg.lstsq(design[keep], sites[ok, 3][keep], rcond=None)
        res = np.hypot(design @ cx - sites[ok, 2], design @ cy - sites[ok, 3])
        x0, y0, px, py = cx[2], cy[2], cx[0], -cy[1]
    return cx, cy, res, int(ok.sum())


# ------------------------------------------------------------------ step 3
def crop(a, x, y, hw):
    xi, yi = int(round(x)), int(round(y))
    if xi - hw < 0 or yi - hw < 0 or xi + hw + 1 > a.shape[1] or yi + hw + 1 > a.shape[0]:
        return None
    return a[yi - hw:yi + hw + 1, xi - hw:xi + hw + 1]


def mean_template(img, positions):
    return np.mean([q for q in (crop(img, x, y, NCC_HALF) for x, y in positions) if q is not None], 0)


def ncc_refine(img, p0, tpl):
    """Position of the NCC maximum within +/- NCC_SEARCH px of each start position."""
    new, score = p0.copy(), np.zeros(len(p0))
    tz = (tpl - tpl.mean()) / tpl.std()
    hw = tpl.shape[0] // 2
    ones = np.ones_like(tz)
    for i, (x, y) in enumerate(p0):
        reg = crop(img, x, y, hw + NCC_SEARCH)
        if reg is None:
            continue
        s1 = fftconvolve(reg, ones, mode="valid")
        s2 = fftconvolve(reg ** 2, ones, mode="valid")
        sd = np.sqrt(np.maximum(s2 - s1 ** 2 / tz.size, 1e-6))
        r = fftconvolve(reg, tz[::-1, ::-1], mode="valid") / sd / np.sqrt(tz.size)
        j = np.unravel_index(np.argmax(r), r.shape)
        new[i] = (x + j[1] - NCC_SEARCH, y + j[0] - NCC_SEARCH)
        score[i] = r[j]
    return new, score


def refine(img, start):
    """NCC refinement from `start` with a template re-averaged over 3 iterations."""
    tpl = mean_template(img, start)
    for _ in range(3):
        pos, score = ncc_refine(img, start, tpl)
        tpl = mean_template(img, pos)
    return pos, score


def compare(frac, dep):
    """Agreement of window fractions (625 sites) with the deposited 624 indents."""
    idx = (dep.grid_row.values * N_GRID + dep.grid_col.values).astype(int)
    T, P = dep.wc_fraction.values, dep.sem_phase_WC.values
    f = frac[idx]
    q = np.isfinite(f)
    ph = (f[q] >= 0.5).astype(int)
    d = np.abs(f[q] - T[q])
    return dict(n=int(q.sum()), pearson_r=float(np.corrcoef(f[q], T[q])[0, 1]),
                mean_abs_diff=float(d.mean()), median_abs_diff=float(np.median(d)),
                max_abs_diff=float(d.max()), n_within_0p05=int((d <= 0.05).sum()),
                n_identical=int((d < 1e-9).sum()), phase_agreement=float((ph == P[q]).mean()),
                n_phase_disagree=int((ph != P[q]).sum()), n_WC=int(ph.sum()),
                mean_wc_fraction=float(f[q].mean()))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    plane = load_gray(PLANE)
    lab = load_gray(LABELED)
    px_um = 1.0 / pixel_size_um(PLANE)            # Plane pixels per um
    hp, wp = plane.shape
    rr, cc = grid_index()
    o = {"plane_shape_px": [wp, hp], "plane_px_per_um": px_um}

    # step 1: overlay lattice
    top, bottom = overlay_band(lab)
    band = lab[top:bottom + 1]
    sc = lab.shape[1] / wp                        # overlay px per Plane px
    cx, cy, res_ov, n_sites = register_overlay(band, top)
    ov_px_um = px_um * sc
    o["overlay"] = dict(
        band_rows=[int(top), int(bottom)], scale_overlay_per_plane=sc, sites_located=n_sites,
        affine_x=list(map(float, cx)), affine_y=list(map(float, cy)),
        median_residual_um=float(np.median(res_ov) / ov_px_um),
        p90_residual_um=float(np.percentile(res_ov, 90) / ov_px_um),
        pitch_um=[float(np.hypot(cx[0], cy[0]) / ov_px_um), float(np.hypot(cx[1], cy[1]) / ov_px_um)],
        rotation_deg=float(np.degrees(np.arctan2(cy[0], cx[0]))))

    # step 2: overlay lattice in Plane pixels (vertical flip, band centred in the rescaled frame)
    yoff = (hp * sc - band.shape[0]) / 2
    pos0 = np.c_[(cx[2] + cx[0] * cc + cx[1] * rr) / sc,
                 hp - ((cy[2] + cy[0] * cc + cy[1] * rr) + yoff) / sc]

    # step 3: NCC refinement to the residual impressions
    hpimg = plane - ndi.gaussian_filter(plane, HIGHPASS_SIGMA)
    contrast0 = float(mean_template(hpimg, pos0).std())
    pos1, score = refine(hpimg, pos0)
    tpl = mean_template(hpimg, pos1)
    shift = np.hypot(*(pos1 - pos0).T)
    rng = np.random.default_rng(0)
    rnd = []
    for _ in range(20):
        th = rng.uniform(0, 2 * np.pi, len(pos0))
        rnd.append(float(mean_template(hpimg, pos0 + np.c_[np.cos(th), np.sin(th)] * shift[:, None]).std()))
    o["ncc"] = dict(
        template_contrast_before=contrast0, template_contrast_after=float(tpl.std()),
        random_shift_contrast_mean=float(np.mean(rnd)), random_shift_contrast_max=float(np.max(rnd)),
        median_shift_um=float(np.median(shift) / px_um), p90_shift_um=float(np.percentile(shift, 90) / px_um),
        median_ncc=float(np.median(score)))

    # step 4: affine fit to the refined positions -> registered positions
    design = np.c_[cc, rr, np.ones(len(cc))]
    ax, ay, res_ref = fit_affine(design, pos1[:, 0], pos1[:, 1], 90, 4)
    pos = np.c_[design @ ax, design @ ay]
    o["registered_affine"] = dict(
        description="x_px = a0*col + a1*row + a2, y_px = b0*col + b1*row + b2 (Plane pixels; row, col = grid indices)",
        a=list(map(float, ax)), b=list(map(float, ay)),
        median_residual_um=float(np.median(res_ref) / px_um),
        median_residual_over_pitch=float(np.median(res_ref) / px_um / PITCH_UM),
        p90_residual_um=float(np.percentile(res_ref, 90) / px_um),
        pitch_um=[float(np.hypot(ax[0], ay[0]) / px_um), float(np.hypot(ax[1], ay[1]) / px_um)],
        rotation_deg=float(np.degrees(np.arctan2(ay[0], ax[0]))),
        median_offset_overlay_to_registered_um=float(np.median(np.hypot(*(pos - pos0).T)) / px_um))

    # step 5: Otsu segmentation and window fractions
    ot = otsu_threshold(plane)
    wc_mask = plane > ot
    xlo, xhi = pos[:, 0].min() - WIN_PX / 2, pos[:, 0].max() + WIN_PX / 2
    ylo, yhi = pos[:, 1].min() - WIN_PX / 2, pos[:, 1].max() + WIN_PX / 2
    o["segmentation"] = dict(
        otsu_threshold=ot, window_px=WIN_PX, window_um=WIN_PX / px_um,
        binder_area_fraction_frame=float(1 - wc_mask.mean()),
        binder_area_fraction_mapped_area=float(1 - wc_mask[int(ylo):int(yhi), int(xlo):int(xhi)].mean()))
    frac = {k: window_fraction(wc_mask, p) for k, p in
            [("overlay", pos0), ("ncc_refined", pos1), ("registered", pos)]}

    # comparison with the deposited table (624 indents)
    dep = load_registration_table()
    cmp_ = {k: compare(f, dep) for k, f in frac.items()}
    cmp_["deposited"] = dict(n=len(dep), n_WC=int(dep.sem_phase_WC.sum()),
                             mean_wc_fraction=float(dep.wc_fraction.mean()))
    o["comparison_with_deposited"] = cmp_

    # sensitivity: NCC refinement restarted from the registered lattice (passes 2 and 3)
    sens, start = [], pos
    for k in (2, 3):
        p_k, _ = refine(hpimg, start)
        bx, by, res_k = fit_affine(design, p_k[:, 0], p_k[:, 1], 90, 4)
        start = np.c_[design @ bx, design @ by]
        sens.append(dict(pass_=k, median_shift_from_pass1_um=float(np.median(np.hypot(*(p_k - pos).T)) / px_um),
                         median_residual_um=float(np.median(res_k) / px_um),
                         pitch_um=[float(np.hypot(bx[0], by[0]) / px_um), float(np.hypot(bx[1], by[1]) / px_um)],
                         agreement=compare(window_fraction(wc_mask, start), dep)))
    o["repeated_refinement_passes"] = sens

    # outputs
    tab = pd.DataFrame(dict(site=np.arange(len(rr)), grid_row=rr.astype(int), grid_col=cc.astype(int),
                            x_overlay_px=pos0[:, 0], y_overlay_px=pos0[:, 1],
                            x_ncc_px=pos1[:, 0], y_ncc_px=pos1[:, 1], ncc_score=score,
                            x_px=pos[:, 0], y_px=pos[:, 1],
                            wc_fraction=frac["registered"], sem_phase_WC=(frac["registered"] >= 0.5).astype(int)))
    tab = tab.merge(dep[["test", "grid_row", "grid_col", "wc_fraction", "sem_phase_WC"]].rename(
        columns={"wc_fraction": "wc_fraction_deposited", "sem_phase_WC": "sem_phase_WC_deposited"}),
        on=["grid_row", "grid_col"], how="left")
    tab["test"] = tab["test"].astype("Int64")
    tab.to_csv(OUT / "registered_positions_mapE.csv", index=False, float_format="%.6g")
    with open(OUT / "sem_registration_mapE.json", "w") as fh:
        json.dump(o, fh, indent=1)
    print(json.dumps({k: o[k] for k in ("overlay", "ncc", "registered_affine", "segmentation")}, indent=1))
    print(json.dumps(cmp_, indent=1))
    print(json.dumps(sens, indent=1))


if __name__ == "__main__":
    main()
