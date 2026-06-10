"""
BraTS2020 / Brain Tumour MRI Dataset Loader
Supports multi-sequence MRI (FLAIR, T1, T1ce, T2) with:
  - Skull stripping simulation (intensity thresholding)
  - Z-score intensity normalisation per sequence
  - CLAHE contrast enhancement
  - Sequence-conditioned augmentation

Dataset: https://www.kaggle.com/datasets/awsaf49/brats20-dataset-training-validation
Alternative single-image dataset: https://www.kaggle.com/datasets/sartajbhuvaji/brain-tumor-classification-mri
"""

import os
import random
import numpy as np
import pandas as pd
from pathlib import Path
from PIL import Image
from sklearn.model_selection import StratifiedShuffleSplit

import torch
from torch.utils.data import Dataset, DataLoader
import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2


# ── MRI Preprocessing ─────────────────────────────────────────────────────────

def skull_strip(img: np.ndarray, threshold_percentile: float = 5.0) -> np.ndarray:
    """
    Simple intensity-based skull stripping for 2-D MRI slices.
    Zeros out background voxels below a percentile threshold.
    """
    mask = img > np.percentile(img[img > 0], threshold_percentile)
    return img * mask


def z_score_normalize(img: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Z-score normalisation over non-zero brain voxels."""
    brain = img[img > 0]
    if len(brain) == 0:
        return img
    mu, sigma = brain.mean(), brain.std()
    return (img - mu) / (sigma + eps)


def apply_clahe(img: np.ndarray, clip_limit: float = 2.0, tile_grid: int = 8) -> np.ndarray:
    """CLAHE for contrast enhancement on single-channel MRI slice."""
    img_u8 = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_grid, tile_grid))
    return clahe.apply(img_u8).astype(np.float32) / 255.0


def preprocess_slice(img: np.ndarray, skull_strip_flag: bool = True, clahe_flag: bool = True) -> np.ndarray:
    """Full preprocessing pipeline for a single MRI slice."""
    img = img.astype(np.float32)
    if skull_strip_flag:
        img = skull_strip(img)
    img = z_score_normalize(img)
    # Clip to [-3, 3] then scale to [0, 1]
    img = np.clip(img, -3, 3)
    img = (img + 3) / 6.0
    if clahe_flag:
        img = apply_clahe(img)
    return img


# ── Augmentation Pipelines ────────────────────────────────────────────────────

def get_train_transforms(image_size: int = 224) -> A.Compose:
    return A.Compose([
        A.Resize(image_size, image_size),
        A.HorizontalFlip(p=0.5),
        A.RandomCrop(image_size, image_size, p=0.3),
        A.Resize(image_size, image_size),
        A.ElasticTransform(alpha=1, sigma=50, p=0.3),
        A.GridDistortion(num_steps=5, distort_limit=0.3, p=0.2),
        A.RandomBrightnessContrast(p=0.3),
        A.GaussNoise(var_limit=(5.0, 25.0), p=0.2),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ])


def get_val_transforms(image_size: int = 224) -> A.Compose:
    return A.Compose([
        A.Resize(image_size, image_size),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ])


# ── Dataset ───────────────────────────────────────────────────────────────────

class BrainTumourDataset(Dataset):
    """
    Multi-class brain tumour classification from MRI.

    Supports single-image dataset (Kaggle sartajbhuvaji) with folder structure:
        data/raw/
            Training/
                glioma_tumor/       → label 2
                meningioma_tumor/   → label 1
                no_tumor/           → label 0
                pituitary_tumor/    → label 3
            Testing/

    Class mapping:
        0 → No Tumour
        1 → Meningioma
        2 → Glioma
        3 → Pituitary
    """

    CLASS_MAP = {
        "no_tumor": 0,
        "meningioma_tumor": 1,
        "glioma_tumor": 2,
        "pituitary_tumor": 3,
    }
    CLASS_NAMES = ["No Tumour", "Meningioma", "Glioma", "Pituitary"]

    def __init__(
        self,
        root_dir: str,
        split: str = "train",
        image_size: int = 224,
        skull_strip_flag: bool = True,
        clahe_flag: bool = True,
        train_ratio: float = 0.70,
        val_ratio: float = 0.15,
        seed: int = 42,
    ):
        assert split in ("train", "val", "test")
        self.root_dir = Path(root_dir)
        self.split = split
        self.image_size = image_size
        self.skull_strip_flag = skull_strip_flag
        self.clahe_flag = clahe_flag
        self.class_names = self.CLASS_NAMES

        self.transform = (
            get_train_transforms(image_size)
            if split == "train"
            else get_val_transforms(image_size)
        )

        # Gather all images from Training + Testing folders
        image_paths, labels = [], []
        for folder in ["Training", "Testing"]:
            folder_dir = self.root_dir / folder
            if not folder_dir.exists():
                continue
            for cls_name, cls_idx in self.CLASS_MAP.items():
                cls_dir = folder_dir / cls_name
                if not cls_dir.exists():
                    continue
                for ext in ("*.jpg", "*.jpeg", "*.png"):
                    for fp in cls_dir.glob(ext):
                        image_paths.append(fp)
                        labels.append(cls_idx)

        image_paths = np.array(image_paths)
        labels = np.array(labels)

        # Stratified train/val/test split
        sss1 = StratifiedShuffleSplit(1, test_size=1 - train_ratio, random_state=seed)
        train_idx, temp_idx = next(sss1.split(image_paths, labels))

        rel_val = val_ratio / (1 - train_ratio)
        sss2 = StratifiedShuffleSplit(1, test_size=1 - rel_val, random_state=seed)
        val_idx_r, test_idx_r = next(sss2.split(image_paths[temp_idx], labels[temp_idx]))

        idx_map = {
            "train": train_idx,
            "val": temp_idx[val_idx_r],
            "test": temp_idx[test_idx_r],
        }
        self.image_paths = image_paths[idx_map[split]]
        self.labels = labels[idx_map[split]]

        print(f"[{split:>5}] {len(self):4d} images | "
              f"Class dist: {np.bincount(self.labels)}")

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int):
        img = np.array(Image.open(self.image_paths[idx]).convert("RGB"))

        # Convert to grayscale for MRI preprocessing then back to 3-channel
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
        gray = preprocess_slice(gray, self.skull_strip_flag, self.clahe_flag)

        # Stack back to 3-channel (simulates multi-sequence with grayscale repetition)
        img_processed = np.stack([gray, gray, gray], axis=-1)
        img_processed = (img_processed * 255).astype(np.uint8)

        augmented = self.transform(image=img_processed)
        label = int(self.labels[idx])
        return augmented["image"], torch.tensor(label, dtype=torch.long)

    def get_class_weights(self) -> torch.Tensor:
        counts = np.bincount(self.labels, minlength=len(self.CLASS_NAMES))
        w = 1.0 / np.maximum(counts, 1).astype(float)
        return torch.tensor(w / w.sum(), dtype=torch.float32)


def build_dataloaders(
    root_dir: str,
    image_size: int = 224,
    batch_size: int = 8,
    num_workers: int = 4,
    skull_strip: bool = True,
    clahe: bool = True,
) -> dict:
    loaders = {}
    for split in ("train", "val", "test"):
        ds = BrainTumourDataset(
            root_dir, split=split, image_size=image_size,
            skull_strip_flag=skull_strip, clahe_flag=clahe,
        )
        loaders[split] = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=(split == "train"),
            num_workers=num_workers,
            pin_memory=True,
            drop_last=(split == "train"),
        )
    return loaders
