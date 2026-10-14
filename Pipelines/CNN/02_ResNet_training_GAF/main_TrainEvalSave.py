
"""
Train and evaluate a two-branch ResNet34 classifier using GASF
images generated from nanoindentation hardness and stiffness curves.

Saves the trained model and training metrics.
"""

from pathlib import Path

import torch
import torch.nn as nn
from torchvision import transforms
from torch.optim.lr_scheduler import StepLR

from custom_dataset import CustomDataset
from multiresnet34 import MultiResNet34
from utils import (
    split_dataset_stratify_label_and_rate,
    evaluate_model,
    train_model,
    count_classes,
)

# ------------------------------------------------------------
# Project paths
# ------------------------------------------------------------

SCRIPT_DIR = Path(__file__).resolve().parent
CNN_DIR = SCRIPT_DIR.parent
PIPELINES_DIR = CNN_DIR.parent
PROJECT_ROOT = PIPELINES_DIR.parent

CNN_OUTPUT_DIR = PROJECT_ROOT / "Outputs" / "CNN"

IMAGES_DIR = (
    CNN_OUTPUT_DIR / "generated_images" / "Train_generated_images"
)

MODELS_DIR = CNN_OUTPUT_DIR / "trained_models"
TEST_RESULTS_DIR = CNN_OUTPUT_DIR / "test_set_results"

MODEL_PATH = (
    MODELS_DIR / "Hardmetal-resnet34_custom-2curves.pth"
)

METRICS_PATH = TEST_RESULTS_DIR / "metrics_CNN.xlsx"


# ------------------------------------------------------------
# User config
# ------------------------------------------------------------

NUM_CLASSES = 2
CURVE_TYPES = ["Hardness", "Stiffness"]
NUM_CURVES = len(CURVE_TYPES)

# Strain-rate groups
MAPS_RATE_SLOW = ("Map-A", "Map-B")
MAPS_RATE_FAST = ("Map-C", "Map-D")

# Training hyperparameters
BATCH_SIZE = 32
LEARNING_RATE = 1e-4
NUM_EPOCHS = 25
TEST_SIZE = 0.2
RANDOM_STATE = 42

# DataLoader
NUM_WORKERS = 4
PIN_MEMORY = torch.cuda.is_available()

torch.backends.cudnn.benchmark = True



# ------------------------------------------------------------
# Main workflow
# ------------------------------------------------------------

def main():

    # Create output directories
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    TEST_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Check generated images
    if not IMAGES_DIR.is_dir():
        raise FileNotFoundError(
            f"Generated images not found: {IMAGES_DIR}"
        )

    print(f"Images directory: {IMAGES_DIR}")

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

    print("Loading dataset...")

    dataset = CustomDataset(
        root_dir=IMAGES_DIR,
        curve_types=CURVE_TYPES,
        transform=transform,
    )

    print("Total samples:", len(dataset))
    print("Classes found:", dataset.classes)
    print("Class_to_idx:", dataset.class_to_idx)

    # --------------------------------------------------------
    # Stratified train/test split
    # --------------------------------------------------------

    print("Splitting dataset by label and strain-rate group...")

    train_loader, test_loader, train_subset, test_subset = (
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

    # Check class distribution
    train_counts = count_classes(train_loader)
    test_counts = count_classes(test_loader)

    print(f"Training class distribution: {train_counts}")
    print(f"Test class distribution: {test_counts}")

    # Check map distribution
    def map_id(name):
        return str(name).split("_")[0]

    train_maps = [
        map_id(dataset.test_groups[i][1])
        for i in train_subset.indices
    ]

    test_maps = [
        map_id(dataset.test_groups[i][1])
        for i in test_subset.indices
    ]

    print("Training map counts:")
    for map_name in sorted(set(train_maps)):
        print(f"  {map_name}: {train_maps.count(map_name)}")

    print("Test map counts:")
    for map_name in sorted(set(test_maps)):
        print(f"  {map_name}: {test_maps.count(map_name)}")

    # --------------------------------------------------------
    # Device and model
    # --------------------------------------------------------

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Device: {device}")

    model = MultiResNet34(
        num_classes=NUM_CLASSES,
        num_curves=NUM_CURVES,
    ).to(device)

    # --------------------------------------------------------
    # Loss, optimizer, and scheduler
    # --------------------------------------------------------

    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=1e-4,
    )

    scheduler = StepLR(
        optimizer,
        step_size=8,
        gamma=0.5,
    )

    # --------------------------------------------------------
    # Train model
    # --------------------------------------------------------

    print("Starting training...")

    train_model(
        model,
        train_loader,
        test_loader,
        optimizer,
        criterion,
        NUM_EPOCHS,
        device,
        scheduler,
        metrics_path=METRICS_PATH,
    )

    # --------------------------------------------------------
    # Evaluate model
    # --------------------------------------------------------

    print("\nEvaluating model...")

    accuracy, precision, recall, f1 = evaluate_model(
        model, test_loader, device
    )

    print(
        f"Accuracy: {accuracy:.4f}, "
        f"Precision: {precision:.4f}, "
        f"Recall: {recall:.4f}, "
        f"F1-score: {f1:.4f}"
    )

    # --------------------------------------------------------
    # Print per-sample predictions
    # --------------------------------------------------------

    print("\nPredictions for each test sample:")

    model.eval()

    with torch.no_grad():
        for images, labels, test_names in test_loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            predicted = outputs.argmax(dim=1)

            for name, true_label, pred_label in zip(
                test_names, labels, predicted
            ):
                print(
                    f"Testname: {name} | "
                    f"True label: {true_label.item()} | "
                    f"Predicted label: {pred_label.item()}"
                )

    # --------------------------------------------------------
    # Save trained model
    # --------------------------------------------------------

    torch.save(model.state_dict(), MODEL_PATH)

    print(f"\nModel saved to: {MODEL_PATH}")
    print(f"Training metrics saved to: {METRICS_PATH}")


if __name__ == "__main__":
    main()
