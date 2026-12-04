"""
Utility functions for CNN dataset splitting, training, and evaluation.
"""

import collections
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)
from torch.utils.data import DataLoader, Subset


# ------------------------------------------------------------
# Stratified split by class and strain-rate group
# (alternative; not used for the published model)
# ------------------------------------------------------------

def split_dataset_stratify_label_and_rate(
    dataset,
    batch_size,
    test_size=0.2,
    random_state=42,
    num_workers=4,
    pin_memory=True,
    maps_rate_slow=("Map-A", "Map-B"),
    maps_rate_fast=("Map-C", "Map-D", "Map-E"),
):
    """
    Split the dataset by class label and strain-rate group.

    The split preserves representation of both classes and
    strain-rate groups in the training and test subsets.
    """

    indices = np.arange(len(dataset))
    y = np.array(dataset.labels, dtype=int)

    # Extract map names from sample filenames
    names = [
        name for _, name in dataset.test_groups
    ]

    def get_map_id(name):
        return str(name).split("_")[0]

    # 0: slow, 1: fast, 2: unknown
    rate_group = []

    for name in names:
        map_name = get_map_id(name)

        if map_name in maps_rate_slow:
            rate_group.append(0)
        elif map_name in maps_rate_fast:
            rate_group.append(1)
        else:
            rate_group.append(2)

    rate_group = np.array(rate_group, dtype=int)

    # Combine class and strain-rate group for stratification
    strata = np.array([
        f"{label}_{rate}"
        for label, rate in zip(y, rate_group)
    ], dtype=object)

    if np.any(rate_group == 2):
        unknown = sorted({
            get_map_id(name)
            for name, rate in zip(names, rate_group)
            if rate == 2
        })

        print("[WARN] Unknown map IDs:", unknown)
        print(
            "[WARN] Unknown samples were assigned "
            "rate_group=2."
        )

    train_idx, test_idx = train_test_split(
        indices,
        test_size=test_size,
        random_state=random_state,
        stratify=strata,
    )

    train_subset = Subset(dataset, train_idx)
    test_subset = Subset(dataset, test_idx)

    train_loader = DataLoader(
        train_subset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    test_loader = DataLoader(
        test_subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    return train_loader, test_loader, train_subset, test_subset


# ------------------------------------------------------------
# Random (unstratified) split, as used for the published model
# ------------------------------------------------------------

def split_dataset(
    dataset,
    batch_size,
    test_size=0.2,
    random_state=42,
    num_workers=4,
    pin_memory=True,
):
    """Random unstratified split (1078 curves: 862 train, 216 test)."""

    indices = np.arange(len(dataset))

    train_idx, test_idx = train_test_split(
        indices,
        test_size=test_size,
        random_state=random_state,
    )

    train_subset = Subset(dataset, train_idx)
    test_subset = Subset(dataset, test_idx)

    train_loader = DataLoader(
        train_subset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    test_loader = DataLoader(
        test_subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    return train_loader, test_loader, train_subset, test_subset


# ------------------------------------------------------------
# Count samples per class
# ------------------------------------------------------------

def count_classes(loader):
    """Count class labels in a DataLoader."""

    counter = collections.Counter()

    for _, labels, _ in loader:
        counter.update(labels.tolist())

    return counter


# ------------------------------------------------------------
# Train model
# ------------------------------------------------------------

def train_model(
    model,
    train_loader,
    test_loader,
    optimizer,
    criterion,
    num_epochs,
    device,
    scheduler,
    metrics_path="training_log.xlsx",
):
    """Train the model and save performance metrics for each epoch."""

    results = {
        "epoch": [],
        "training_loss": [],
        "training_accuracy": [],
        "validation_accuracy": [],
        "validation_precision": [],
        "validation_recall": [],
        "validation_f1": [],
    }

    for epoch in range(1, num_epochs + 1):

        model.train()
        total_loss = 0.0
        correct = 0
        total = 0

        all_preds = []
        all_labels = []

        for imgs, labels, _ in train_loader:

            imgs = imgs.to(device)
            labels = labels.to(device)

            outputs = model(imgs)
            loss = criterion(outputs, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

        avg_loss = total_loss / len(train_loader)
        train_acc = 100 * correct / total

        print(
            f"Epoch {epoch}/{num_epochs} - "
            f"Loss: {avg_loss:.4f}, "
            f"Accuracy: {train_acc:.2f}%"
        )

        # Evaluate after each epoch
        val_acc, val_prec, val_rec, val_f1 = evaluate_model(
            model, test_loader, device
        )

        scheduler.step()

        # Store metrics
        results["epoch"].append(epoch)
        results["training_loss"].append(avg_loss)
        results["training_accuracy"].append(train_acc)
        results["validation_accuracy"].append(val_acc * 100)
        results["validation_precision"].append(val_prec * 100)
        results["validation_recall"].append(val_rec * 100)
        results["validation_f1"].append(val_f1 * 100)

    # Save training history
    metrics_path = Path(metrics_path)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)

    df = pd.DataFrame(results)
    df.to_excel(metrics_path, index=False)

    print(f"Saved training metrics to: {metrics_path}")


# ------------------------------------------------------------
# Evaluate model
# ------------------------------------------------------------

def evaluate_model(model, loader, device):
    """Compute classification metrics on a dataset."""

    model.eval()

    y_true = []
    y_pred = []

    with torch.no_grad():
        for imgs, labels, _ in loader:

            imgs = imgs.to(device)
            labels = labels.to(device)

            outputs = model(imgs)
            preds = outputs.argmax(dim=1)

            y_true.extend(labels.cpu().numpy())
            y_pred.extend(preds.cpu().numpy())

    print("Confusion Matrix:")
    print(confusion_matrix(y_true, y_pred))

    print("Classification Report:")
    print(classification_report(y_true, y_pred))

    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average="weighted")
    rec = recall_score(y_true, y_pred, average="weighted")
    f1 = f1_score(y_true, y_pred, average="weighted")

    return acc, prec, rec, f1
