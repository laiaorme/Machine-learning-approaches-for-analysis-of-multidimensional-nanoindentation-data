"""Acquisition parameters of maps A-E recomputed from the raw CSM files.

Computes, for every indent of the five 25 x 25 maps, the number and sampling interval of the
loading-segment points, the displacement rate (linear fit of displacement against time over the
loading segment), the loading duration and displacement increment, the displacement and the
maximum contact depth reached at the end of loading, the CSM displacement amplitude before
contact and during loading, the temperature drift within the indent, and the stage position.
Per map it reports medians and 5-95th percentiles, the grid vectors of the serpentine 25 x 25
lattice fitted to the stage positions, and the spacing-to-depth ratio used for the
Phani-Oliver criterion.

Inputs : Data/Map-A ... Data/Map-E (raw FemtoTools exports, file *_N.txt = test N).
Outputs: Outputs/Validation/05_scalar_baselines_and_acquisition/acquisition_parameters.json
         Outputs/Validation/05_scalar_baselines_and_acquisition/acquisition_per_indent.csv
Article: Section 2 (Materials and methods: grid spacing, displacement rate, peak displacement,
         CSM amplitude, maximum contact depth about 83 nm for maps A and B and about 130 nm for
         maps C to E; spacing of about 9.5 and 13 times the maximum depth), Supplementary
         Section 7 (acquisition conditions), Supplementary Section 8 (temperature log, loading
         duration 10 s or 1.5 s, CSM amplitude during loading), Supplementary Section 11.
Environment: exact RF stack (NumPy 1.26.4, pandas); no random numbers are used.
"""
import time

import numpy as np
import pandas as pd

from _helpers import MAPS, OUT, loading_segment, map_files, read_raw, write_json

GRID_N = 25


def per_indent(m, t, path):
    df, stem = read_raw(path)
    L = loading_segment(df)
    pre = df[df["Phase"] == 1]
    tl = L["Time"].to_numpy(float)
    dl = L["Displacement"].to_numpy(float) * 1000          # nm
    hc = L["Contact Depth"].to_numpy(float) * 1000         # nm
    temp = df["Temperature"].to_numpy(float)
    return dict(
        map=m, test=t, stem=stem, n_rows=len(df),
        phases=",".join(str(int(p)) for p in sorted(df["Phase"].dropna().unique())),
        n_loading=len(L),
        dt_ms=float(np.median(np.diff(tl)) * 1000),
        disp_rate_nm_s=float(np.polyfit(tl - tl[0], dl, 1)[0]),
        loading_duration_s=float(tl[-1] - tl[0]),
        disp_increment_nm=float(dl[-1] - dl[0]),
        hmax_end_nm=float(L["HMax"].to_numpy(float)[-1] * 1000),
        hc_max_nm=float(np.nanmax(hc)),
        hc_end_nm=float(hc[-1]),
        amp_before_contact_nm=float(np.nanmedian(pre["Amplitude pos"].to_numpy(float)) * 1000),
        amp_loading_nm=float(np.nanmedian(L["Amplitude pos"].to_numpy(float)) * 1000),
        temp_start_C=float(np.nanmean(temp[:20])), temp_end_C=float(np.nanmean(temp[-20:])),
        posY_um=float(df["Pos Y"].iloc[0]), posZ_um=float(df["Pos Z"].iloc[0]),
    )


def lattice_fit(g):
    """Least-squares fit of the stage positions to origin + i*a + j*b on the serpentine lattice
    (row i = test // 25; column j runs forwards on even rows and backwards on odd rows)."""
    t = g.test.to_numpy()
    i = t // GRID_N
    j = np.where(i % 2 == 0, t % GRID_N, GRID_N - 1 - t % GRID_N)
    M = np.c_[np.ones(len(t)), i, j]
    P = g[["posY_um", "posZ_um"]].to_numpy()
    c, *_ = np.linalg.lstsq(M, P, rcond=None)
    res = np.linalg.norm(P - M @ c, axis=1)
    return dict(row_vector_um=c[1].tolist(), col_vector_um=c[2].tolist(),
                row_step_um=float(np.linalg.norm(c[1])), col_step_um=float(np.linalg.norm(c[2])),
                residual_um_median=float(np.median(res)), residual_um_max=float(res.max()))


def stats(x):
    x = np.asarray(x, float)
    return dict(median=float(np.nanmedian(x)), p5=float(np.nanpercentile(x, 5)),
                p95=float(np.nanpercentile(x, 95)), min=float(np.nanmin(x)), max=float(np.nanmax(x)))


def main():
    t0 = time.time()
    rows = [per_indent(m, t, p) for m in MAPS for t, p in map_files(m)]
    D = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    D.to_csv(OUT / "acquisition_per_indent.csv", index=False)

    summary = {}
    for m, g in D.groupby("map"):
        lat = lattice_fit(g)
        step = 0.5 * (lat["row_step_um"] + lat["col_step_um"])
        s = dict(n_files=len(g), tests_0_to_624=g.test.tolist() == list(range(625)),
                 stems=sorted(g.stem.unique()),
                 phases_present=sorted({p for ps in g.phases for p in ps.split(",")}),
                 lattice=lat,
                 temp_within_indent_abs_C=stats((g.temp_end_C - g.temp_start_C).abs()),
                 temp_range_over_map_C=float(max(g.temp_start_C.max(), g.temp_end_C.max())
                                             - min(g.temp_start_C.min(), g.temp_end_C.min())))
        for c in ["n_loading", "dt_ms", "disp_rate_nm_s", "loading_duration_s", "disp_increment_nm",
                  "hmax_end_nm", "hc_max_nm", "hc_end_nm", "amp_before_contact_nm", "amp_loading_nm"]:
            s[c] = stats(g[c])
        s["spacing_over_max_displacement"] = float(round(step) * 1000 / s["hmax_end_nm"]["median"])
        summary[m] = s

    out = dict(per_map=summary, runtime_s=time.time() - t0)
    write_json(out, "acquisition_parameters.json")
    print(f"{'map':4}{'step_um':>9}{'rate_nm/s':>11}{'dur_s':>7}{'dt_ms':>7}{'hmax_nm':>9}"
          f"{'hc_max_med':>11}{'amp0_nm':>9}{'ampL_nm':>9}{'dT_map':>8}{'s/h':>6}")
    for m, s in summary.items():
        print(f"{m:4}{s['lattice']['row_step_um']:9.3f}{s['disp_rate_nm_s']['median']:11.2f}"
              f"{s['loading_duration_s']['median']:7.2f}{s['dt_ms']['median']:7.2f}"
              f"{s['hmax_end_nm']['median']:9.1f}{s['hc_max_nm']['median']:11.1f}"
              f"{s['amp_before_contact_nm']['median']:9.2f}{s['amp_loading_nm']['median']:9.2f}"
              f"{s['temp_range_over_map_C']:8.2f}{s['spacing_over_max_displacement']:6.1f}")
    print(f"runtime {out['runtime_s']:.0f} s")


if __name__ == "__main__":
    main()
