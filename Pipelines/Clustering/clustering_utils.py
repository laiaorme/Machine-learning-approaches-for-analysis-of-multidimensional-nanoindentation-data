
"""
Functions used for unsupervised Map-E clustering.
"""

from pathlib import Path
import json
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "Data" / "Map-E"
GRID_FILE = PROJECT_ROOT / "Data" / "slice_mapE.txt"
OUTPUT_ROOT = PROJECT_ROOT / "Outputs" / "Clustering" / "Map-E"


def minmax_01(x):
    x = np.asarray(x, dtype=float)
    if not len(x):
        return x

    lo, hi = np.nanmin(x), np.nanmax(x)

    if not np.isfinite(lo) or not np.isfinite(hi) or hi == lo:
        return np.zeros_like(x)

    return (x - lo) / (hi - lo)


def downsample_equispaced(x, target_len):
    """Reproduce index-based resampling and endpoint padding."""
    x = np.asarray(x, dtype=float)

    if len(x) == target_len:
        return x.astype(np.float32, copy=False)

    if len(x) < target_len:
        fill = x[-1] if len(x) else 0.0
        return np.pad(
            x,
            (0, target_len - len(x)),
            constant_values=fill,
        ).astype(np.float32)

    indices = np.linspace(
        0, len(x) - 1, target_len
    ).astype(int)

    return x[indices].astype(np.float32)


def process_test_file(
    file_path,
    depth_min_nm=20,
    depth_max_nm=100,
):
    """Return normalized stiffness and hardness curves."""

    with open(
        file_path, encoding="latin1", errors="ignore"
    ) as stream:
        lines = stream.readlines()

    header = next(
        (
            i for i, line in enumerate(lines)
            if line.strip().startswith("Index")
        ),
        None,
    )

    if header is None:
        return None

    df = pd.read_csv(
        file_path,
        sep="\t",
        header=header,
        skiprows=[header + 1],
        encoding="latin1",
        engine="python",
    )

    df.columns = df.columns.astype(str).str.strip()

    required = [
        "Contact Depth",
        "Hardness",
        "Stiffness",
    ]

    if any(col not in df.columns for col in required):
        return None

    for col in required:
        df[col] = pd.to_numeric(
            df[col], errors="coerce"
        )

    df = df.dropna(subset=required)

    depth_nm = (
        df["Contact Depth"].to_numpy() * 1000
    )

    df = df.loc[
        (depth_nm >= depth_min_nm)
        & (depth_nm <= depth_max_nm)
        & (df["Hardness"] > 1)
    ].sort_values("Contact Depth")

    if len(df) < 5:
        return None

    hardness = (
        df["Hardness"].to_numpy(dtype=float) / 1000.0
    )

    stiffness = df["Stiffness"].to_numpy(dtype=float)

    n = len(df)
    win = int(max(5, n * 0.1))

    if win % 2 == 0:
        win += 1

    if win >= n:
        win = (
            n - 1 if (n - 1) % 2 == 1
            else n - 2
        )

    if win < 3:
        win = 3

    def smooth(values):
        median = (
            pd.Series(values)
            .rolling(
                win,
                center=True,
                min_periods=win // 2,
            )
            .median()
            .bfill()
            .ffill()
            .to_numpy(dtype=float)
        )

        return savgol_filter(
            median,
            win,
            2,
            mode="interp",
        )

    return (
        minmax_01(smooth(stiffness)),
        minmax_01(smooth(hardness)),
    )


def load_map_e_samples(
    target_array=17,
    target_len=169,
    depth_min_nm=20,
    depth_max_nm=100,
):
    """
    Join FemtoTools curves with exported Map-E properties.

    Match TXT filenames to slice_mapE.txt using test number.
    Sort metadata and curves together to preserve row alignment.
    """

    grid = pd.read_csv(GRID_FILE, sep="\t")
    grid.columns = grid.columns.str.strip()

    required = [
        "TestID",
        "X",
        "Y",
        "HARDNESS",
        "MODULUS",
    ]

    missing = sorted(
        set(required) - set(grid.columns)
    )

    if missing:
        raise ValueError(
            f"Missing fields in {GRID_FILE.name}: {missing}"
        )

    for col in required:
        grid[col] = pd.to_numeric(
            grid[col], errors="coerce"
        )

    if (
        grid["TestID"].isna().any()
        or grid["TestID"].duplicated().any()
    ):
        raise ValueError(
            "Missing or duplicate TestID in slice_mapE.txt"
        )

    grid = grid.set_index("TestID")

    txt_files = sorted(DATA_DIR.glob("*.txt"))

    if not txt_files:
        raise FileNotFoundError(
            f"No TXT curves found in {DATA_DIR}"
        )

    records = []
    seen = set()

    for file_path in txt_files:
        match = re.search(
            r"_(\d+)_(\d+)$",
            file_path.stem,
        )

        if (
            match is None
            or int(match.group(1)) != target_array
        ):
            continue

        test_id = int(match.group(2))

        if test_id not in grid.index:
            print(
                f"[SKIP] Test {test_id}: "
                f"no row in {GRID_FILE.name}"
            )
            continue

        if test_id in seen:
            raise ValueError(
                f"Multiple TXT files for test {test_id}"
            )

        seen.add(test_id)

        processed = process_test_file(
            file_path,
            depth_min_nm,
            depth_max_nm,
        )

        if processed is None:
            print(
                f"[SKIP] Test {test_id}: "
                "invalid/insufficient curve data"
            )
            continue

        stiff, hard = processed
        row = grid.loc[test_id]

        physical_values = row[
            ["X", "Y", "HARDNESS", "MODULUS"]
        ].to_numpy(dtype=float)

        if not np.isfinite(physical_values).all():
            print(
                f"[SKIP] Test {test_id}: "
                "invalid physical properties"
            )
            continue

        records.append({
            "test_num": test_id,
            "test_name": file_path.stem,
            "X_um": float(row["X"]),
            "Y_um": float(row["Y"]),
            "Hardness_GPa": (
                float(row["HARDNESS"]) / 1000
            ),
            "Elastic_Modulus_GPa": (
                float(row["MODULUS"]) / 1000
            ),
            "stiffness_curve": downsample_equispaced(
                stiff, target_len
            ),
            "hardness_curve": downsample_equispaced(
                hard, target_len
            ),
        })

    if not records:
        raise RuntimeError(
            "No matched valid Map-E curves found"
        )

    # Keep the curves and their metadata aligned.
    records.sort(key=lambda r: r["test_num"])

    meta = pd.DataFrame([
        {
            key: value
            for key, value in record.items()
            if not key.endswith("_curve")
        }
        for record in records
    ])

    x_stiff = np.stack([
        r["stiffness_curve"] for r in records
    ])

    x_hard = np.stack([
        r["hardness_curve"] for r in records
    ])

    print(
        f"Valid samples: {len(meta)} / "
        f"{len(txt_files)} TXT files"
    )

    return meta, x_stiff, x_hard


def build_features(
    meta,
    x_stiff,
    x_hard,
    feature_mode="curves_HE",
    use_pca=True,
    n_components=4,
    random_state=42,
):
    """
    Build standardized clustering features.

    Modes:
        H_only:    depth-averaged hardness only (Fig. 3, Supp. Fig. 8)
        HE_only:   depth-averaged hardness and elastic modulus
        curves_HE: stiffness curves + hardness curves + H + E

    The curves_HE mode retains the original scalar weighting.
    """

    scalar = StandardScaler().fit_transform(
        meta[
            ["Hardness_GPa", "Elastic_Modulus_GPa"]
        ].to_numpy(dtype=float)
    )

    if feature_mode == "H_only":
        combined = scalar[:, :1]

    elif feature_mode == "HE_only":
        combined = scalar

    elif feature_mode == "curves_HE":
        stiff_s = StandardScaler().fit_transform(
            x_stiff
        )

        hard_s = StandardScaler().fit_transform(
            x_hard
        )

        scalar_weight = np.sqrt(
            x_stiff.shape[1]
        )

        combined = np.hstack([
            stiff_s,
            hard_s,
            scalar * scalar_weight,
        ])

    else:
        raise ValueError(
            "feature_mode must be 'H_only', 'HE_only' or 'curves_HE'"
        )

    explained = None

    if use_pca:
        if not 1 <= n_components <= min(combined.shape):
            raise ValueError(
                f"Invalid PCA components {n_components} "
                f"for shape {combined.shape}"
            )

        pca = PCA(
            n_components=n_components,
            random_state=random_state,
        )

        X = pca.fit_transform(combined)
        explained = pca.explained_variance_ratio_

        print(
            "PCA variance ratios:",
            np.round(explained, 4),
        )
        print(
            "Cumulative explained variance:",
            round(float(explained.sum()), 4),
        )

    else:
        X = combined

    print(f"Cluster feature matrix: {X.shape}")

    return X, explained


def experiment_name(feature_mode, use_pca):
    if feature_mode in ("H_only", "HE_only") and not use_pca:
        return feature_mode

    suffix = "PCA" if use_pca else "no_PCA"
    return f"{feature_mode}_{suffix}"


def relabel_by_hardness(meta, raw_labels):
    """Number clusters in ascending mean experimental hardness."""

    raw_labels = np.asarray(
        raw_labels, dtype=int
    )

    means = {
        int(c): float(
            meta.loc[
                raw_labels == c, "Hardness_GPa"
            ].mean()
        )
        for c in np.unique(raw_labels)
    }

    order = sorted(
        means,
        key=lambda c: (means[c], c),
    )

    lookup = {
        old: new for new, old in enumerate(order)
    }

    labels = np.array(
        [lookup[c] for c in raw_labels],
        dtype=int,
    )

    stats = []

    for old in order:
        cl = lookup[old]
        frame = meta.loc[labels == cl]

        stats.append({
            "cluster": cl,
            "original_cluster": old,
            "n_tests": len(frame),
            "hardness_mean_GPa": (
                frame["Hardness_GPa"].mean()
            ),
            "hardness_std_GPa": (
                frame["Hardness_GPa"].std(ddof=0)
            ),
            "elastic_modulus_mean_GPa": (
                frame["Elastic_Modulus_GPa"].mean()
            ),
            "elastic_modulus_std_GPa": (
                frame["Elastic_Modulus_GPa"].std(ddof=0)
            ),
            "percentage": (
                100 * len(frame) / len(meta)
            ),
        })

    return labels, pd.DataFrame(stats)


def save_clustering_results(
    meta,
    raw_labels,
    output_dir,
    method,
    config,
    explained=None,
    show_plots=True,
):
    """Export assignments, statistics, metadata and cluster maps."""

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    labels, stats = relabel_by_hardness(
        meta, raw_labels
    )

    assignments = meta.copy()
    assignments["cluster"] = labels

    stem = f"cluster_assignments_mapE_{method}"

    assignments[
        ["test_num", "cluster"]
    ].to_csv(
        output_dir / f"{stem}.txt",
        sep="\t",
        index=False,
    )

    assignments.to_excel(
        output_dir / f"{stem}.xlsx",
        index=False,
    )

    stats.to_excel(
        output_dir / f"cluster_stats_mapE_{method}.xlsx",
        index=False,
    )

    (output_dir / "configuration.json").write_text(
        json.dumps(config, indent=2),
        encoding="utf-8",
    )

    if explained is not None:
        pd.DataFrame({
            "component": np.arange(
                1, len(explained) + 1
            ),
            "explained_variance_ratio": explained,
            "cumulative_variance": np.cumsum(explained),
        }).to_csv(
            output_dir / "pca_explained_variance.csv",
            index=False,
        )

    palette = (
        ["blue", "yellow", "black", "red"]
        if len(stats) == 4
        else [
            plt.get_cmap("tab10")(i % 10)
            for i in range(len(stats))
        ]
    )

    for kind in ("HE", "XY"):
        fig, ax = plt.subplots(
            figsize=(8, 8),
            dpi=300,
        )

        for cl in stats["cluster"]:
            subset = assignments.loc[
                assignments["cluster"] == cl
            ]

            if kind == "HE":
                x = subset["Elastic_Modulus_GPa"]
                y = subset["Hardness_GPa"]
                marker, size = "o", 100
            else:
                x = subset["X_um"]
                y = subset["Y_um"]
                marker, size = "s", 180

            ax.scatter(
                x,
                y,
                s=size,
                marker=marker,
                c=[palette[int(cl)]],
                edgecolors="white",
                linewidths=0.5,
                label=f"Cluster {cl}",
            )

        if kind == "HE":
            ax.set_xlabel("Elastic modulus [GPa]")
            ax.set_ylabel("Hardness [GPa]")
        else:
            ax.set_xlabel("X position [µm]")
            ax.set_ylabel("Y position [µm]")
            ax.set_aspect("equal")

        ax.legend()
        fig.tight_layout()

        fig.savefig(
            output_dir / f"clusters_{kind}.png",
            bbox_inches="tight",
        )

        if not show_plots:
            plt.close(fig)

    if show_plots:
        plt.show()

    print(stats.to_string(index=False))
    print(f"Saved clustering results to {output_dir}")
