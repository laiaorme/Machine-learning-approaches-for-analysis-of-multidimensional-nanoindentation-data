import os
from PIL import Image
import torch
from torch.utils.data import Dataset


class CustomDataset(Dataset):
    def __init__(self, root_dir, curve_types, transform=None):
        """
        root_dir: base folder containing subfolders per class and per curve type
        curve_types: list of folder names to load, e.g. ['load', 'load_derivative', ...]
        transform: torchvision transforms to apply to each image
        """
        self.root_dir = root_dir
        self.curve_types = curve_types
        self.transform = transform
        self.test_groups = []  # will hold dicts of {curve_type: image_path}
        self.labels = []  # numeric label per test sample

        # Dynamically discover class names from subdirectories
        self.classes = sorted([
            d for d in os.listdir(root_dir)
            if os.path.isdir(os.path.join(root_dir, d))
        ])
        self.class_to_idx = {cls: idx for idx, cls in enumerate(self.classes)}

        # Build list of samples: one entry per test name per class
        for label in self.classes:
            label_dir = os.path.join(root_dir, label)
            first_curve_dir = os.path.join(label_dir, self.curve_types[0])
            for test_name in sorted(os.listdir(first_curve_dir)):
                group = {}
                missing = False
                for ct in self.curve_types:
                    img_path = os.path.join(label_dir, ct, test_name)
                    if not os.path.exists(img_path):
                        print(f"Warning: Missing image for curve '{ct}' at {img_path}. Skipping sample {test_name}.")
                        missing = True
                        break
                    group[ct] = img_path
                if missing:
                    continue
                self.test_groups.append((group, test_name))
                self.labels.append(self.class_to_idx[label])

        self.print_label_counts()

    def __len__(self):
        return len(self.test_groups)

    def __getitem__(self, idx):
        sample, name = self.test_groups[idx]
        images = []
        # Load each curve image, apply transform if provided
        for ct in self.curve_types:
            img = Image.open(sample[ct]).convert('RGB')
            if self.transform:
                img = self.transform(img)
            images.append(img)

        # Stack into tensor of shape (num_curves, 3, H, W) 3RGF, heigh and width redimentioned images
        images = torch.stack(images)
        label = self.labels[idx]
        return images, label, name

    def print_label_counts(self):
        counts = {lbl: self.labels.count(lbl) for lbl in set(self.labels)}
        for lbl, cnt in counts.items():
            print(f"Label {lbl}: {cnt} instances")
