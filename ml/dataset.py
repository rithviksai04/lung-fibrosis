"""
PyTorch Dataset for lung fibrosis binary classification.

Expects directory structure:
  data/processed/
    fibrosis/
      scan_001.npy
      scan_002.npy
    normal/
      scan_100.npy
      scan_101.npy

OR a CSV file with columns: filepath, label (0=normal, 1=fibrosis)
"""

from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

# CLAHE always applied first (deterministic, same for train+val)
# Then augmentations for training only
train_transform = A.Compose([
    A.CLAHE(clip_limit=(2, 4), tile_grid_size=(8, 8), p=1.0),
    A.HorizontalFlip(p=0.5),
    A.Affine(
        scale=(0.9, 1.1),
        translate_percent={"x": (-0.05, 0.05), "y": (-0.05, 0.05)},
        rotate=(-15, 15),
        p=0.4,
    ),
    A.GaussNoise(std_range=(0.01, 0.05), p=0.2),
    A.RandomBrightnessContrast(brightness_limit=0.1, contrast_limit=0.1, p=0.3),
    A.GaussianBlur(blur_limit=(3, 5), p=0.15),
    A.CoarseDropout(
        num_holes_range=(1, 4),
        hole_height_range=(0.03, 0.08),
        hole_width_range=(0.03, 0.08),
        fill=0, p=0.25,
    ),
    A.Normalize(mean=0.5, std=0.5),
])

# Same CLAHE + normalize for validation
val_transform = A.Compose([
    A.CLAHE(clip_limit=(2, 4), tile_grid_size=(8, 8), p=1.0),
    A.Normalize(mean=0.5, std=0.5),
])


class FibrosisDataset(Dataset):
    """Binary classification dataset: fibrosis (1) vs normal (0)."""

    def __init__(
        self,
        data_dir: str,
        split: str = "train",
        transform: A.Compose | None = None,
    ):
        self.data_dir = Path(data_dir)
        self.split = split
        self.transform = transform or (train_transform if split == "train" else val_transform)

        self.samples: list[tuple[Path, int]] = []
        self._load_from_directory()

    def _load_from_directory(self) -> None:
        """Load samples from subdirectories. 'normal' = 0, everything else = 1."""
        subdirs = sorted([d for d in self.data_dir.iterdir() if d.is_dir()])
        if not subdirs:
            print(f"  WARNING: No subdirectories found in {self.data_dir}")
            return

        # Assign labels: "normal" gets 0, all other folders get 1
        for subdir in subdirs:
            label_id = 0 if subdir.name == "normal" else 1
            for ext in ("*.npy", "*.png", "*.jpg", "*.jpeg"):
                for filepath in sorted(subdir.glob(ext)):
                    self.samples.append((filepath, label_id))

        print(f"[{self.split}] Loaded {len(self.samples)} samples")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        filepath, label = self.samples[idx]

        if filepath.suffix == ".npy":
            image = np.load(filepath)
        else:
            image = cv2.imread(str(filepath), cv2.IMREAD_GRAYSCALE)
            image = cv2.resize(image, (224, 224))
            image = image.astype(np.float32) / 255.0

        # albumentations expects HxW or HxWxC
        if image.ndim == 2:
            image = image[:, :, np.newaxis]  # HxWx1

        augmented = self.transform(image=image)
        image = augmented["image"]

        # Convert to CxHxW tensor
        if isinstance(image, np.ndarray):
            image = torch.from_numpy(image)
        if image.ndim == 2:
            image = image.unsqueeze(0)
        elif image.ndim == 3 and image.shape[-1] in (1, 3):
            image = image.permute(2, 0, 1)

        # Repeat grayscale to 3 channels for pretrained models
        if image.shape[0] == 1:
            image = image.repeat(3, 1, 1)

        return image, label
