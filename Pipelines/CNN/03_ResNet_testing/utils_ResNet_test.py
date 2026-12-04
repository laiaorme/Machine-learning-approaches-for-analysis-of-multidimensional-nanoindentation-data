
"""Preprocess FemtoTools curves and run MC-dropout CNN inference."""

from pathlib import Path

import matplotlib.cm as cm
import numpy as np
import pandas as pd
import torch
from PIL import Image
from pyts.image import GramianAngularField
from scipy.signal import savgol_filter
from torch.amp import autocast
from torchvision import transforms
from torchvision.utils import save_image


DEFAULT_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])


# ------------------------------------------------------------
# File handling
# ------------------------------------------------------------

def _group_files_by_test(txt_data_dir):
    """Group .txt files by the ID after the final underscore."""
    groups = {}

    for path in sorted(Path(txt_data_dir).glob("*.txt")):
        test_id = path.stem.rsplit("_", 1)[-1]
        groups.setdefault(test_id, []).append(path)

    return dict(
        sorted(groups.items(), key=lambda item: (len(item[0]), item[0]))
    )


def _apply_column_mapping(df, col_map):
    """Map instrument column names to Depth, Hardness and Stiffness."""
    df = df.copy()

    for canonical in ("Depth", "Hardness", "Stiffness"):
        actual = col_map.get(canonical, canonical)
        if actual in df.columns and actual != canonical:
            df[canonical] = df[actual]

    return df


# ------------------------------------------------------------
# Signal preprocessing
# ------------------------------------------------------------

def _sg(y, polyorder, max_window):
    """Smooth a curve with a valid odd-length Savitzky-Golay window."""
    y = np.asarray(y, dtype=float)
    n = y.size

    if n < polyorder + 3:
        return y

    window = min(max_window, n if n % 2 else n - 1)
    window = max(window, polyorder + 2)

    if window % 2 == 0:
        window -= 1

    return savgol_filter(y, window, polyorder)


def _series_to_gaf_rgb(series, method, transform):
    """Convert a curve to a viridis RGB GAF, then apply ImageNet normalization."""
    arr = np.asarray(series, dtype=float)

    rng = arr.max() - arr.min()
    arr = np.zeros_like(arr) if rng == 0 else 2 * (arr - arr.min()) / rng - 1

    gaf = GramianAngularField(
        method=method
    ).fit_transform(arr.reshape(1, -1))[0]

    denom = max(gaf.max() - gaf.min(), 1e-12)
    norm = (gaf - gaf.min()) / denom

    rgb = (cm.viridis(norm)[:, :, :3] * 255).astype(np.uint8)

    return transform(Image.fromarray(rgb))


# ------------------------------------------------------------
# Probability and uncertainty
# ------------------------------------------------------------

def _sigmoid_np(x):
    x = np.asarray(x, dtype=float)
    return 1.0 / (1.0 + np.exp(-x))


def _entropy_np(p, eps=1e-12):
    """Shannon entropy for an array of class probability vectors."""
    p = np.clip(p, eps, 1.0)
    return -(p * np.log(p)).sum(axis=1)


def _enable_mc_dropout(model):
    """Enable Dropout while keeping BatchNorm and other modules in eval mode."""
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout):
            module.train()


# ------------------------------------------------------------
# Output helpers
# ------------------------------------------------------------

def _unknown_row(test_id, passes, calibrated=False):
    """Return the original output schema for a test without a valid prediction."""
    row = {
        "Test": str(test_id),
        "T": int(passes),
        "Predicted_mean": "unknown",
        "Accepted": 0,
        "Confidence_mean": 0.0,
        "Class_0_mean": 0.0,
        "Class_1_mean": 0.0,
        "Class_0_std": 0.0,
        "Class_1_std": 0.0,
        "H_mean": 0.0,
        "mean_H": 0.0,
        "mutual_info": 0.0,
        "logit_diff_mean": 0.0,
        "logit_diff_std": 0.0,
    }

    if calibrated:
        row.update({
            "Predicted_mean_cal": "unknown",
            "Confidence_mean_cal": 0.0,
            "Class_0_mean_cal": 0.0,
            "Class_1_mean_cal": 0.0,
            "Class_0_std_cal": 0.0,
            "Class_1_std_cal": 0.0,
        })

    return row


def _save_debug_gaf(tensors, curves, test_id, output_dir):
    """Save inverse-normalized model inputs for visual comparison with training."""
    output_dir.mkdir(parents=True, exist_ok=True)

    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

    for tensor, curve in zip(tensors, curves):
        image = (tensor.detach().cpu().clone() * std + mean).clamp(0, 1)
        save_image(image, output_dir / f"test_{test_id}_{curve}.png")


# ------------------------------------------------------------
# Monte Carlo dropout inference
# ------------------------------------------------------------

@torch.inference_mode()
def infer_from_txt_folder_mc(
    txt_data_dir,
    model,
    device,
    *,
    target_curves,
    depth_windows,
    results_xlsx,
    early_min_depth,
    min_vals,
    min_seq_len,
    threshold,
    T=35,
    polyorder=3,
    max_window=51,
    gaf_method="summation",
    transform=DEFAULT_TRANSFORM,
    smooth_curves=frozenset({"Hardness", "Stiffness"}),
    col_map=None,
    temp_T=None,
    debug_save_gaf=False,
    use_amp=False,
):
    """
    Predict Map-E tests with T stochastic passes through the trained CNN.

    Class 0 is binder; class 1 is WC.

    Mean class probabilities are computed by averaging probabilities
    across MC passes. Tests below the confidence threshold are
    labeled as 'unknown'.

    The mean logit difference is exported for subsequent calibration.

    use_amp enables float16 autocast on CUDA; it is off by default
    (the published map-E results were computed in float32).
    """
    col_map = col_map or {}
    groups = _group_files_by_test(txt_data_dir)

    if not groups:
        raise FileNotFoundError(f"No .txt curves found in {txt_data_dir}")

    if T < 1:
        raise ValueError("The number of MC passes T must be positive.")

    if temp_T is not None and temp_T <= 0:
        raise ValueError("temp_T must be positive.")

    output_path = Path(results_xlsx)

    if output_path.suffix.lower() != ".xlsx":
        raise ValueError(f"Expected an .xlsx output path: {output_path}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    debug_dir = output_path.parent / "debug_gaf_inputs"

    model.eval()
    _enable_mc_dropout(model)

    required = ["Depth", "Hardness", "Stiffness"]
    rows = []
    use_amp = use_amp and device.type == "cuda"

    for test_id, files in groups.items():
        parts = []
        depth_mins_raw = []

        # ----------------------------------------------------
        # 1. Read and clean raw curves
        # ----------------------------------------------------

        for file_path in files:
            df = pd.read_csv(
                file_path,
                sep="\t",
                skiprows=[0, 1, 3],
                engine="python",
                encoding="latin1",
            )

            df = _apply_column_mapping(df, col_map)

            missing = [col for col in required if col not in df.columns]

            if missing:
                print(f"[WARN] {file_path.name} missing columns: {missing}")

                alias = col_map.get("Depth", "Depth")

                if alias in df.columns:
                    depth_mins_raw.append(
                        pd.to_numeric(
                            df[alias], errors="coerce"
                        ).min(skipna=True)
                    )
                elif "Depth" in df.columns:
                    depth_mins_raw.append(
                        pd.to_numeric(
                            df["Depth"], errors="coerce"
                        ).min(skipna=True)
                    )

                continue

            for col in required:
                df[col] = pd.to_numeric(df[col], errors="coerce")

            depth_mins_raw.append(df["Depth"].min(skipna=True))

            df = df.dropna(subset=required)

            df = df[
                (df["Hardness"] >= min_vals["Hardness"])
                & (df["Stiffness"] >= min_vals["Stiffness"])
            ]

            if not df.empty:
                parts.append(df)

        # ----------------------------------------------------
        # 2. Early-depth exclusion
        # ----------------------------------------------------

        finite_depths = np.asarray(depth_mins_raw, dtype=float)
        finite_depths = finite_depths[np.isfinite(finite_depths)]

        if finite_depths.size and finite_depths.min() > early_min_depth:
            rows.append(_unknown_row(test_id, T, temp_T is not None))
            print(f"Test {test_id} -> unknown (early depth rule)")
            continue

        if not parts:
            rows.append(_unknown_row(test_id, T, temp_T is not None))
            print(f"Test {test_id} -> unknown (no valid rows)")
            continue

        df = pd.concat(parts, ignore_index=True).sort_values("Depth")

        # ----------------------------------------------------
        # 3. Convert hardness and stiffness curves to GAF
        # ----------------------------------------------------

        tensors = []

        for curve in target_curves:
            low, high = depth_windows[curve]

            curve_values = df.loc[
                (df["Depth"] > low) & (df["Depth"] < high),
                curve,
            ].to_numpy()

            if curve_values.size < min_seq_len:
                tensors = []
                break

            if curve in smooth_curves:
                curve_values = _sg(
                    curve_values, polyorder, max_window
                )

            tensors.append(
                _series_to_gaf_rgb(
                    curve_values, gaf_method, transform
                )
            )

        if not tensors:
            rows.append(_unknown_row(test_id, T, temp_T is not None))
            print(f"Test {test_id} -> unknown (short depth-window data)")
            continue

        if debug_save_gaf and len(rows) < 5:
            _save_debug_gaf(
                tensors, target_curves, test_id, debug_dir
            )

        sample = (
            torch.stack(tensors, dim=0)
            .unsqueeze(0)
            .to(device, non_blocking=True)
        )

        # ----------------------------------------------------
        # 4. Monte Carlo dropout inference
        # ----------------------------------------------------

        z_passes = []

        for _ in range(T):
            if use_amp:
                with autocast(
                    device_type="cuda",
                    dtype=torch.float16,
                ):
                    logits = model(sample)
            else:
                logits = model(sample)

            z_passes.append(
                (logits[:, 1] - logits[:, 0])
                .squeeze(0)
                .float()
                .cpu()
                .numpy()
            )

        z_passes = np.asarray(
            z_passes, dtype=float
        ).reshape(-1)

        z_mean = float(z_passes.mean())
        z_std = float(z_passes.std())

        # ----------------------------------------------------
        # 5. Probabilities and uncertainty
        # ----------------------------------------------------

        p1_each = _sigmoid_np(z_passes)

        probs_per_pass = np.stack(
            [1.0 - p1_each, p1_each],
            axis=1,
        )

        mean_probs = probs_per_pass.mean(axis=0)
        std_probs = probs_per_pass.std(axis=0)

        predicted = int(mean_probs.argmax())
        max_probability = float(mean_probs[predicted])

        predictive_entropy = float(
            _entropy_np(mean_probs.reshape(1, -1))[0]
        )

        mean_entropy = float(
            _entropy_np(probs_per_pass).mean()
        )

        mutual_information = float(
            predictive_entropy - mean_entropy
        )

        accepted = int(max_probability >= threshold)

        row = {
            "Test": str(test_id),
            "T": int(T),
            "Predicted_mean": predicted if accepted else "unknown",
            "Accepted": accepted,
            "Confidence_mean": round(max_probability, 6),
            "Class_0_mean": round(float(mean_probs[0]), 6),
            "Class_1_mean": round(float(mean_probs[1]), 6),
            "Class_0_std": round(float(std_probs[0]), 6),
            "Class_1_std": round(float(std_probs[1]), 6),
            "H_mean": round(predictive_entropy, 6),
            "mean_H": round(mean_entropy, 6),
            "mutual_info": round(mutual_information, 6),
            "logit_diff_mean": round(z_mean, 6),
            "logit_diff_std": round(z_std, 6),
        }

        # ----------------------------------------------------
        # 6. Optional temperature scaling per MC pass
        # ----------------------------------------------------

        if temp_T is not None:
            p1_cal = _sigmoid_np(z_passes / float(temp_T))

            probs_cal = np.stack(
                [1.0 - p1_cal, p1_cal],
                axis=1,
            )

            mean_cal = probs_cal.mean(axis=0)
            std_cal = probs_cal.std(axis=0)

            predicted_cal = int(mean_cal.argmax())
            max_cal = float(mean_cal[predicted_cal])

            row.update({
                "Predicted_mean_cal": (
                    predicted_cal if accepted else "unknown"
                ),
                "Confidence_mean_cal": round(max_cal, 6),
                "Class_0_mean_cal": round(float(mean_cal[0]), 6),
                "Class_1_mean_cal": round(float(mean_cal[1]), 6),
                "Class_0_std_cal": round(float(std_cal[0]), 6),
                "Class_1_std_cal": round(float(std_cal[1]), 6),
            })

        rows.append(row)

        print(
            f"Test {test_id} -> {row['Predicted_mean']} "
            f"@ {max_probability:.3f} "
            f"| MI: {mutual_information:.3f} "
            f"| z mean/std: {z_mean:.2f}/{z_std:.2f} "
            f"| p(WC): {mean_probs[1]:.3f} +/- {std_probs[1]:.3f}"
        )

    # --------------------------------------------------------
    # 7. Save results
    # --------------------------------------------------------

    pd.DataFrame(rows).to_excel(
        output_path,
        index=False,
        engine="openpyxl",
    )

    print(f"Results saved to: {output_path}")

    return rows
