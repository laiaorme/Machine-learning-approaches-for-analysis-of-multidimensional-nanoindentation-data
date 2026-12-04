
"""Run Monte Carlo dropout inference on the held-out Map-E curves.

Stored weights, contact depth above 10 nm with no upper limit (the training
window), T = 35 passes, seed 0 (Methods 3.2.1).
"""


from pathlib import Path
import sys

import torch

SCRIPT_DIR = Path(__file__).resolve().parent
CNN_DIR = SCRIPT_DIR.parent
PROJECT_ROOT = CNN_DIR.parent.parent

# Import the architecture from the training directory
TRAINING_DIR = CNN_DIR / "02_ResNet_training_GAF"

if str(TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(TRAINING_DIR))

from multiresnet34 import MultiResNet34
from utils_ResNet_test import infer_from_txt_folder_mc

DATA_DIR = PROJECT_ROOT / "Data" / "Map-E"
MODEL_PATH = (
    PROJECT_ROOT / "Outputs" / "CNN" / "trained_models"
    / "Hardmetal-resnet34_custom-2curves.pth"
)
RESULTS_PATH = (
    PROJECT_ROOT / "Outputs" / "CNN" / "map_E_predictions"
    / "Results_mapE_MC_logits.xlsx"
)


def main():
    target_curves = ["Hardness", "Stiffness"]
    # Contact depth in micrometers: every point above 10 nm, no upper limit
    depth_windows = {
        "Hardness": (0.01, float("inf")),
        "Stiffness": (0.01, float("inf")),
    }

    early_min_depth = 0.011
    min_vals = {"Hardness": 1.0, "Stiffness": 1.0}
    min_seq_len = 8
    threshold = 0.90
    polyorder = 3
    max_window = 51
    gaf_method = "summation"
    mc_passes = 35
    mc_seed = 0
    debug_save_gaf = False

    col_map = {
        "Depth": "Contact Depth",
        "Hardness": "Hardness",
        "Stiffness": "Stiffness",
    }

    if not DATA_DIR.is_dir():
        raise FileNotFoundError(f"Map-E data directory not found: {DATA_DIR}")
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"CNN checkpoint not found: {MODEL_PATH}")

    torch.manual_seed(mc_seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    # A checkpoint already contains the trained backbone weights.
    # Avoid downloading ImageNet weights during inference.
    model = MultiResNet34(
        num_classes=2,
        num_curves=len(target_curves),
        use_pretrained=False,
    )

    state = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model = model.to(device)
    model.eval()

    infer_from_txt_folder_mc(
        txt_data_dir=DATA_DIR,
        model=model,
        device=device,
        target_curves=target_curves,
        depth_windows=depth_windows,
        results_xlsx=RESULTS_PATH,
        early_min_depth=early_min_depth,
        min_vals=min_vals,
        min_seq_len=min_seq_len,
        threshold=threshold,
        T=mc_passes,
        polyorder=polyorder,
        max_window=max_window,
        gaf_method=gaf_method,
        smooth_curves={"Hardness", "Stiffness"},
        col_map=col_map,
        debug_save_gaf=debug_save_gaf,
    )


if __name__ == "__main__":
    main()
