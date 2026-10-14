
"""
Export logits and probabilities for the CNN test set.

Loads a trained two-branch ResNet34, recreates the original
stratified split, and saves per-sample predictions to Excel.
"""

from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F
from torchvision import transforms

from custom_dataset import CustomDataset
from multiresnet34 import MultiResNet34
from utils import split_dataset_stratify_label_and_rate

# ------------------------------------------------------------
# Project paths
# ------------------------------------------------------------

SCRIPT_DIR = Path(__file__).resolve().parent
CNN_DIR = SCRIPT_DIR.parent
PIPELINES_DIR = CNN_DIR.parent
PROJECT_ROOT = PIPELINES_DIR.parent

CNN_OUTPUT_DIR = PROJECT_ROOT / "Outputs" / "CNN"

ROOT_DIR = (
    CNN_OUTPUT_DIR / "generated_images" / "Train_generated_images"
)

MODEL_PTH = (
    CNN_OUTPUT_DIR / "trained_models"
    / "Hardmetal-resnet34_custom-2curves.pth"
)

TEST_RESULTS_DIR = CNN_OUTPUT_DIR / "test_set_results"

OUT_XLSX = (
    TEST_RESULTS_DIR / "testsplit_outputs_logits_probs.xlsx"
)

# ------------------------------------------------------------
# User config
# ------------------------------------------------------------

CURVE_TYPES = ["Hardness", "Stiffness"]
NUM_CLASSES = 2
NUM_CURVES = 2

BATCH_SIZE = 32
TEST_SIZE = 0.2
RANDOM_STATE = 42

# Must match the training split
MAPS_RATE_SLOW = ("Map-A", "Map-B")
MAPS_RATE_FAST = ("Map-C", "Map-D")

NUM_WORKERS = 4
PIN_MEMORY = torch.cuda.is_available()


# ------------------------------------------------------------
# Main workflow
# ------------------------------------------------------------

def main():

    TEST_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    if not MODEL_PTH.is_file():
        raise FileNotFoundError(
            f"Trained model not found: {MODEL_PTH}"
        )

    # --------------------------------------------------------
    # Image transforms
    # --------------------------------------------------------

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    # --------------------------------------------------------
    # Load dataset
    # --------------------------------------------------------

    dataset = CustomDataset(
        root_dir=ROOT_DIR,
        curve_types=CURVE_TYPES,
        transform=transform,
    )

    print(f"Image directory: {ROOT_DIR}")
    print(f"Total samples: {len(dataset)}")
    print(f"Classes: {dataset.classes}")
    print(f"Class mapping: {dataset.class_to_idx}")

    # --------------------------------------------------------
    # Recreate train/test split
    # --------------------------------------------------------

    _, test_loader, _, test_subset = (
        split_dataset_stratify_label_and_rate(
            dataset,
            batch_size=BATCH_SIZE,
            test_size=TEST_SIZE,
            random_state=RANDOM_STATE,
            num_workers=NUM_WORKERS,
            pin_memory=PIN_MEMORY,
            maps_rate_slow=MAPS_RATE_SLOW,
            maps_rate_fast=MAPS_RATE_FAST,
        )
    )

    def map_id(name):
        return str(name).split("_")[0]

    test_maps = [
        map_id(dataset.test_groups[i][1])
        for i in test_subset.indices
    ]

    print("Test map counts:")
    for map_name in sorted(set(test_maps)):
        print(f"  {map_name}: {test_maps.count(map_name)}")

    # --------------------------------------------------------
    # Load trained model
    # --------------------------------------------------------

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    # Pretrained weights are unnecessary when loading a checkpoint
    model = MultiResNet34(
        num_classes=NUM_CLASSES,
        num_curves=NUM_CURVES,
        use_pretrained=False,
    )

    state_dict = torch.load(
        MODEL_PTH,
        map_location="cpu",
        weights_only=True,
    )

    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    # --------------------------------------------------------
    # Export per-sample predictions
    # --------------------------------------------------------

    rows = []
    correct = 0
    total = 0

    with torch.inference_mode():
        for imgs, y_true, names in test_loader:

            imgs = imgs.to(device, non_blocking=True)
            y_true = y_true.to(device, non_blocking=True)

            logits = model(imgs)
            probs = F.softmax(logits, dim=1)
            pred = logits.argmax(dim=1)

            correct += (pred == y_true).sum().item()
            total += y_true.numel()

            logits_np = logits.detach().cpu().numpy()
            probs_np = probs.detach().cpu().numpy()
            y_np = y_true.detach().cpu().numpy()
            pred_np = pred.detach().cpu().numpy()

            for name, yt, pr, (l0, l1), (p0, p1) in zip(
                names, y_np, pred_np, logits_np, probs_np
            ):
                rows.append({
                    "test_name": str(name),
                    "y_true": int(yt),
                    "pred": int(pr),
                    "correct": int(pr == yt),
                    "logit0": float(l0),
                    "logit1": float(l1),
                    "p0": float(p0),
                    "p1": float(p1),
                })

    # --------------------------------------------------------
    # Save results
    # --------------------------------------------------------

    accuracy = correct / total if total else 0.0

    df = pd.DataFrame(rows)
    df.to_excel(OUT_XLSX, index=False)

    print(f"\nSaved results to: {OUT_XLSX}")
    print(f"Test accuracy: {accuracy:.4f}")

    if not df.empty:
        print(
            "True labels:",
            df["y_true"].value_counts().sort_index().to_dict()
        )
        print(
            "Predicted labels:",
            df["pred"].value_counts().sort_index().to_dict()
        )
        print(
            "Accuracy from Excel:",
            float(df["correct"].mean())
        )
        print(
            "Mean P(class 1) by true class:",
            df.groupby("y_true")["p1"].mean().to_dict()
        )


if __name__ == "__main__":
    main()
