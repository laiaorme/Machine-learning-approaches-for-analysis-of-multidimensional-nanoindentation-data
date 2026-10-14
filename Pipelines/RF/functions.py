import os
import glob
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
import joblib

# ----------------------------
# Functions to save TXT
# ----------------------------
def build_depth_axis_nm(depth_min_nm: float, depth_max_nm: float, n_points: int):
    """Canonical depth axis matching the resampled curve length."""
    return np.linspace(depth_min_nm, depth_max_nm, n_points, dtype=float)


def save_pca_loadings_txt(pca_obj, depth_nm, out_txt_path, sep: str = "\t"):
    """
    Save TXT with columns: depth_nm <sep> PC1 <sep> PC2 ...
    Rows correspond to depth points.
    """
    comps = np.asarray(pca_obj.components_, dtype=float)   # shape: (k, n_points)
    mat = np.column_stack([depth_nm.astype(float), comps.T])
    header = sep.join(["depth_nm"] + [f"PC{i+1}" for i in range(comps.shape[0])])
    out_dir = os.path.dirname(out_txt_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    np.savetxt(out_txt_path, mat, fmt="%.10g", delimiter=sep, header=header, comments="")


def save_explained_variance_txt(pca_obj, out_txt_path, sep: str = "\t"):
    """Save explained variance ratio in a 2-line TXT: header + values."""
    evr = np.asarray(pca_obj.explained_variance_ratio_, dtype=float)
    header = sep.join([f"PC{i+1}" for i in range(len(evr))])
    line = sep.join([f"{v:.10g}" for v in evr])
    out_dir = os.path.dirname(out_txt_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(out_txt_path, "w", encoding="utf-8") as f:
        f.write(header + "\n")
        f.write(line + "\n")

# =========================
# I/O helpers
# =========================
def load_labels(excel_path):
    """Read test names and labels from Excel (Sheet1 with columns: test_name, label)."""
    df = pd.read_excel(excel_path, sheet_name='Sheet1')
    return df['test_name'].tolist(), df['label'].tolist()


def get_test_filepath(base_dir, test_name):
    """
    Resolve file path for names like 'Map-A_Test123'.

    Strategy:
      1) Try base_dir/Map-A/*_123.txt (fast path).
      2) Fallback: recursive search under base_dir preferring paths that contain 'Map-A'.
    """
    t = str(test_name).strip()
    try:
        map_tag = t.split('_')[0].strip()      # 'Map-A'
        num     = t.split('Test')[1].strip()   # '123'
    except Exception:
        raise ValueError(f"Unexpected test_name format: {test_name}")

    # Fast path
    cand_dir = os.path.join(base_dir, map_tag)
    if os.path.isdir(cand_dir):
        hits = sorted(glob.glob(os.path.join(cand_dir, f"*_{num}.txt")))
        if hits:
            return hits[0]

    # Fallback: recursive search preferring folders containing map_tag
    pattern = os.path.join(base_dir, "**", f"*_{num}.txt")
    hits = sorted(glob.glob(pattern, recursive=True))
    pref = [h for h in hits if map_tag.lower() in h.lower()]
    if pref:
        return pref[0]
    if hits:
        return hits[0]

    raise FileNotFoundError(f"No TXT for {test_name} under {base_dir}")


# =========================
# Curve processing
# =========================
def _minmax_01(x):
    """Min-Max scale to [0, 1]. Edge cases return zeros."""
    x = np.asarray(x, dtype=float)
    if x.size == 0:
        return x
    xmin, xmax = np.nanmin(x), np.nanmax(x)
    rng = xmax - xmin
    if not np.isfinite(xmin) or not np.isfinite(xmax) or rng == 0:
        return np.zeros_like(x, dtype=float)
    return (x - xmin) / rng


def _downsample_equispaced(x, target_len):
    """
    Downsample by equispaced indices (no upsampling).
    If n < target_len, pad with last value to match length.
    """
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n == target_len:
        return x.astype(np.float32, copy=False)
    if n < target_len:
        pad = np.full(target_len - n, x[-1] if n > 0 else 0.0, dtype=float)
        return np.concatenate([x, pad]).astype(np.float32)
    idx = np.linspace(0, n - 1, num=target_len).astype(int)
    return x[idx].astype(np.float32)


def downsample_equispaced(x, target_len):
    """Public wrapper for equispaced downsampling."""
    return _downsample_equispaced(x, target_len)


def process_test_file(file_path, depth_min_nm=10.0, depth_max_nm=100.0, debug=False):
    """
    Read a femto TXT file and return smoothed, normalized curves.

    The logic is aligned with your plotting script:
      - Detect the 'Index' header line.
      - Read with tab separator, using that line as header.
      - Skip the units line.
      - Keep only valid numeric rows.
      - Filter: Contact Depth in [depth_min_nm, depth_max_nm] (in nm)
               Hardness > 1 MPa.
      - Sort by Contact Depth.
      - Convert:
           depth_nm = Contact Depth [um] * 1000
           hardness_raw [GPa] = Hardness [MPa] / 1000
           stiffness_raw [N/m] = Stiffness
      - Smooth hardness and stiffness using:
           median filter (rolling) + Savitzky–Golay.
      - Min-max normalize smoothed curves to [0, 1].

    Returns:
        (stiff_s_norm, hard_s_norm) as 1D numpy arrays.
        If something goes wrong or too few points are left, returns None.
    """
    from scipy.signal import savgol_filter

    try:
        # Detect the line where headers start (the line that begins with "Index")
        with open(file_path, 'r', encoding='latin1', errors='ignore') as f:
            lines = f.readlines()

        hdr_idx = None
        for i, L in enumerate(lines):
            if L.strip().startswith("Index"):
                hdr_idx = i
                break

        if hdr_idx is None:
            if debug:
                print(f"[DEBUG] No 'Index' header found in {file_path}")
            return None

        # Read the file using the detected header row and skip the units row
        df = pd.read_csv(
            file_path,
            sep='\t',
            header=hdr_idx,
            skiprows=[hdr_idx + 1],
            encoding='latin1',
            engine='python'
        )

        # Clean column names
        df.columns = df.columns.astype(str).str.strip()

        required_cols = ["Contact Depth", "Hardness", "Stiffness"]
        for col in required_cols:
            if col not in df.columns:
                if debug:
                    print(f"[DEBUG] Missing column '{col}' in {file_path}")
                return None

        # Convert to numeric and clean NaNs
        df["Contact Depth"] = pd.to_numeric(df["Contact Depth"], errors="coerce")
        df["Hardness"]      = pd.to_numeric(df["Hardness"],      errors="coerce")
        df["Stiffness"]     = pd.to_numeric(df["Stiffness"],     errors="coerce")

        # Drop rows where Hardness is NaN (your explicit request)
        df = df[~df["Hardness"].isna()].copy()
        # Also drop rows where depth or stiffness are NaN (cannot use them anyway)
        df = df.dropna(subset=["Contact Depth", "Stiffness"])

        if df.shape[0] < 5:
            if debug:
                print(f"[DEBUG] Fewer than 5 data rows after NaN filtering in {file_path}")
            return None

        # Build depth in nm
        depth_nm = df["Contact Depth"].to_numpy(dtype=float) * 1000.0

        # Apply physical filters: depth window and hardness threshold
        mask = (
            (depth_nm >= depth_min_nm) &
            (depth_nm <= depth_max_nm) &
            (df["Hardness"].to_numpy(dtype=float) > 1.0)
        )
        df = df.loc[mask].copy()
        depth_nm = depth_nm[mask]

        if df.shape[0] < 5:
            if debug:
                print(f"[DEBUG] Fewer than 5 rows after depth/hardness filtering in {file_path}")
            return None

        # Sort by depth
        order = np.argsort(depth_nm)
        depth_nm = depth_nm[order]
        df = df.iloc[order].reset_index(drop=True)

        # Raw magnitudes (aligned with your plotting script)
        hard_gpa_raw = df["Hardness"].to_numpy(dtype=float) / 1000.0  # MPa -> GPa
        stiff_raw    = df["Stiffness"].to_numpy(dtype=float)          # N/m

        n = len(df)
        if n < 5:
            if debug:
                print(f"[DEBUG] Not enough points (n={n}) in {file_path}")
            return None

        # Robust smoothing: rolling median + Savitzky–Golay
        # Window length ~10% of n, odd, and not larger than n
        win = int(max(5, n * 0.1))
        if win % 2 == 0:
            win += 1
        if win >= n:
            win = n - 1 if (n - 1) % 2 == 1 else n - 2
        if win < 3:
            win = 3

        hard_series = pd.Series(hard_gpa_raw)
        stiff_series = pd.Series(stiff_raw)

        hard_med = hard_series.rolling(win, center=True, min_periods=win // 2).median()
        stiff_med = stiff_series.rolling(win, center=True, min_periods=win // 2).median()

        hard_med_filled = hard_med.bfill().ffill().to_numpy(dtype=float)
        stiff_med_filled = stiff_med.bfill().ffill().to_numpy(dtype=float)

        hard_gpa_s = savgol_filter(hard_med_filled, win, 2, mode="interp")
        stiff_s    = savgol_filter(stiff_med_filled, win, 2, mode="interp")

        if debug:
            print(f"[DEBUG] {file_path} -> n={n}, win={win}")

        # Normalize to [0, 1]
        hard_norm  = _minmax_01(hard_gpa_s)
        stiff_norm = _minmax_01(stiff_s)

        return stiff_norm, hard_norm

    except Exception as e:
        if debug:
            print(f"[DEBUG] Parser error in {file_path}: {e}")
        print(f"Failed processing {file_path}: {e}")
        return None


def balanced_train_test_split(X_idx, y, test_names, test_ratio=0.2):
    """
    Balanced split by label (0/1).

    Returns:
      idx_train, y_train, names_train, idx_test, y_test, names_test
    """
    from sklearn.model_selection import train_test_split

    idx0, idx1 = [], []
    names0, names1 = [], []
    for i, label in enumerate(y):
        if label == 0:
            idx0.append(i)
            names0.append(test_names[i])
        else:
            idx1.append(i)
            names1.append(test_names[i])

    i0_tr, i0_te, n0_tr, n0_te = train_test_split(
        idx0, names0, test_size=test_ratio, random_state=42
    )
    i1_tr, i1_te, n1_tr, n1_te = train_test_split(
        idx1, names1, test_size=test_ratio, random_state=42
    )

    idx_train = i0_tr + i1_tr
    idx_test  = i0_te + i1_te
    names_train = n0_tr + n1_tr
    names_test  = n0_te + n1_te

    y_train = [y[i] for i in idx_train]
    y_test  = [y[i] for i in idx_test]

    return idx_train, y_train, names_train, idx_test, y_test, names_test


# =========================
# PCA + RF
# =========================
def train_separate_pcas_and_rf(X_stiff_train, X_hard_train, y_train,
                               n_components_stiff=10, n_components_hard=10):
    """
    Fit two PCAs (stiffness and hardness) separately,
    concatenate PC scores, and train RandomForest.

    Returns:
      clf, pca_stiff, pca_hard, X_train_feat
    """
    X_stiff_train = np.asarray(X_stiff_train)
    X_hard_train  = np.asarray(X_hard_train)

    pca_stiff = PCA(n_components=n_components_stiff, random_state=42)
    pca_hard  = PCA(n_components=n_components_hard,  random_state=42)

    Z_stiff = pca_stiff.fit_transform(X_stiff_train)
    Z_hard  = pca_hard.fit_transform(X_hard_train)

    print("\n--- PCA Explained Variance ---")
    print("Stiffness PCA: variance per component:",
          np.round(pca_stiff.explained_variance_ratio_, 4))
    print("Stiffness PCA: cumulative variance:",
          np.round(np.sum(pca_stiff.explained_variance_ratio_), 4))
    print("Hardness  PCA: variance per component:",
          np.round(pca_hard.explained_variance_ratio_, 4))
    print("Hardness  PCA: cumulative variance:",
          np.round(np.sum(pca_hard.explained_variance_ratio_), 4))
    print("--------------------------------\n")

    X_feat = np.hstack([Z_stiff, Z_hard])

    clf = RandomForestClassifier(
        n_estimators=300,
        max_features="sqrt",
        random_state=42,
        n_jobs=-1
    )
    clf.fit(X_feat, y_train)
    return clf, pca_stiff, pca_hard, X_feat


def save_model(clf, pca_stiff, pca_hard, output_dir):
    """Save classifier and both PCA objects."""
    os.makedirs(output_dir, exist_ok=True)
    joblib.dump(clf,       os.path.join(output_dir, 'random_forest_model.pkl'))
    joblib.dump(pca_stiff, os.path.join(output_dir, 'pca_stiff.pkl'))
    joblib.dump(pca_hard,  os.path.join(output_dir, 'pca_hard.pkl'))


def predict_with_models(clf, pca_stiff, pca_hard, X_stiff, X_hard):
    """Transform with the two PCAs, concatenate, and predict with RF. Returns (y_pred, y_proba)."""
    X_stiff = np.asarray(X_stiff)
    X_hard  = np.asarray(X_hard)
    Zs = pca_stiff.transform(X_stiff)
    Zh = pca_hard.transform(X_hard)
    X_feat = np.hstack([Zs, Zh])
    return clf.predict(X_feat), clf.predict_proba(X_feat)


def save_test_results(test_names, y_true, y_pred, probas, output_path):
    """Save per-sample predictions with confidence (max probability)."""
    confidences = [float(np.max(p)) for p in probas]
    df = pd.DataFrame({
        'test_name': test_names,
        'true_label': y_true,
        'predicted_label': y_pred,
        'confidence': confidences
    })
    df.to_excel(output_path, index=False)


def save_training_metrics(X_feat, y_train, clf, output_path):
    """Save a simple train accuracy as a sanity check."""
    from sklearn.metrics import accuracy_score
    preds = clf.predict(X_feat)
    acc = accuracy_score(y_train, preds)
    df = pd.DataFrame({'epoch': [1], 'train_accuracy': [acc]})
    df.to_excel(output_path, index=False)
    return acc


def save_pca_explained_variance(pca_stiff, pca_hard, output_path):
    """Save explained variance ratio and cumulative as two Excel sheets."""
    def _df_from_pca(pca_obj):
        ratios = np.asarray(pca_obj.explained_variance_ratio_, dtype=float)
        cum = np.cumsum(ratios)
        comp_idx = np.arange(1, len(ratios) + 1, dtype=int)
        return pd.DataFrame({
            'component': comp_idx,
            'explained_variance_ratio': ratios,
            'cumulative_explained_variance': cum
        })

    df_stiff = _df_from_pca(pca_stiff)
    df_hard  = _df_from_pca(pca_hard)

    with pd.ExcelWriter(output_path) as writer:
        df_stiff.to_excel(writer, sheet_name='stiffness', index=False)
        df_hard.to_excel(writer, sheet_name='hardness', index=False)

def proba_entropy(p, eps=1e-12):
    """Entropia per mostra a partir de probabilitats (més alt = més incertesa)."""
    p = np.clip(p, eps, 1.0)
    return -np.sum(p * np.log(p), axis=1)

def rf_tree_mc_proba(clf, X_feat, n_passes=300, frac_trees=0.6, random_state=42):
    """
    'Monte Carlo' sobre arbres del RandomForest.
    A cada passada, selecciona una fracció d'arbres i calcula la proba mitjana.

    Retorna:
      mean_proba: (n_samples, n_classes) mitjana de probabilitats
      std_proba:  (n_samples, n_classes) desviació estàndard de probabilitats
      entropy:    (n_samples,) entropia de mean_proba
      p05, p95:   (n_samples, n_classes) percentils 5 i 95 de la distribució MC
    """
    X_feat = np.asarray(X_feat)
    rng = np.random.default_rng(random_state)

    trees = clf.estimators_
    n_trees = len(trees)
    m = max(1, int(frac_trees * n_trees))

    all_proba = np.empty((n_passes, X_feat.shape[0], clf.n_classes_), dtype=float)

    for t in range(n_passes):
        idx = rng.integers(0, n_trees, size=m)  # sample with replacement
        all_proba[t] = np.mean([trees[i].predict_proba(X_feat) for i in idx], axis=0)

    mean_proba = all_proba.mean(axis=0)
    std_proba  = all_proba.std(axis=0)
    entropy    = proba_entropy(mean_proba)
    p05        = np.percentile(all_proba, 5, axis=0)
    p95        = np.percentile(all_proba, 95, axis=0)

    return mean_proba, std_proba, entropy, p05, p95



from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    brier_score_loss,
    confusion_matrix
)


def compute_classification_metrics(y_true, y_pred, y_proba=None, positive_class_index=1):
    """
    Compute standard classification metrics for binary classification.

    Parameters
    ----------
    y_true : array-like
        True labels.
    y_pred : array-like
        Predicted labels.
    y_proba : array-like or None
        Predicted probabilities with shape (n_samples, n_classes).
        If provided, ROC-AUC and Brier score will also be computed.
    positive_class_index : int
        Column index in y_proba corresponding to the positive class.

    Returns
    -------
    metrics_dict : dict
        Dictionary with scalar metrics.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    metrics_dict = {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1_score": f1_score(y_true, y_pred, zero_division=0),
    }

    if y_proba is not None:
        y_proba = np.asarray(y_proba)
        if y_proba.ndim == 2 and y_proba.shape[1] > positive_class_index:
            y_score = y_proba[:, positive_class_index]

            # ROC-AUC only makes sense if both classes are present in y_true
            if len(np.unique(y_true)) == 2:
                metrics_dict["roc_auc"] = roc_auc_score(y_true, y_score)
            else:
                metrics_dict["roc_auc"] = np.nan

            metrics_dict["brier_score"] = brier_score_loss(y_true, y_score)
        else:
            metrics_dict["roc_auc"] = np.nan
            metrics_dict["brier_score"] = np.nan
    else:
        metrics_dict["roc_auc"] = np.nan
        metrics_dict["brier_score"] = np.nan

    return metrics_dict


def save_rf_metrics_report(
    y_train, y_pred_train, y_proba_train,
    y_test, y_pred_test, y_proba_test,
    output_path,
    positive_class_index=1
):
    """
    Save train/test RF metrics and confusion matrices into one Excel file.

    Sheets:
      - metrics
      - confusion_train
      - confusion_test
    """
    train_metrics = compute_classification_metrics(
        y_train, y_pred_train, y_proba_train, positive_class_index=positive_class_index
    )
    test_metrics = compute_classification_metrics(
        y_test, y_pred_test, y_proba_test, positive_class_index=positive_class_index
    )

    df_metrics = pd.DataFrame([
        {"split": "train", **train_metrics},
        {"split": "test",  **test_metrics},
    ])

    cm_train = confusion_matrix(y_train, y_pred_train)
    cm_test  = confusion_matrix(y_test, y_pred_test)

    df_cm_train = pd.DataFrame(
        cm_train,
        index=["true_0", "true_1"],
        columns=["pred_0", "pred_1"]
    )

    df_cm_test = pd.DataFrame(
        cm_test,
        index=["true_0", "true_1"],
        columns=["pred_0", "pred_1"]
    )

    with pd.ExcelWriter(output_path) as writer:
        df_metrics.to_excel(writer, sheet_name="metrics", index=False)
        df_cm_train.to_excel(writer, sheet_name="confusion_train")
        df_cm_test.to_excel(writer, sheet_name="confusion_test")

    return df_metrics