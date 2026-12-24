"""MRI preprocessing utilities for JPEG (official dataset) and optional DICOM/NIfTI volumes."""
from __future__ import annotations

from pathlib import Path
from typing import List

import cv2
import numpy as np
from torchvision import transforms

IMAGE_SIZE = 224


def get_train_transforms(image_size: int = IMAGE_SIZE):
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=10),
            transforms.ColorJitter(brightness=0.1, contrast=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )


def get_eval_transforms(image_size: int = IMAGE_SIZE):
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )


def preprocess_jpeg_cv2(path: str | Path, image_size: int = IMAGE_SIZE) -> np.ndarray:
    gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise ValueError(f"Failed to read JPEG image: {path}")
    resized = cv2.resize(gray, (image_size, image_size), interpolation=cv2.INTER_AREA)
    norm = resized.astype(np.float32) / 255.0
    return norm


def load_volumetric_slices(path: str | Path) -> List[np.ndarray]:
    """Optional loader for NIfTI (.nii/.nii.gz) or DICOM (.dcm) volumes."""
    p = Path(path)
    if p.suffix.lower() in {".nii", ".gz"}:
        import nibabel as nib

        vol = nib.load(str(p)).get_fdata()
        return [_normalize_slice(vol[:, :, z]) for z in range(vol.shape[2])]
    if p.suffix.lower() == ".dcm":
        import pydicom

        ds = pydicom.dcmread(str(p))
        return [_normalize_slice(ds.pixel_array)]
    raise ValueError(f"Unsupported MRI format: {p.suffix}")


def _normalize_slice(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float32)
    lo, hi = float(arr.min()), float(arr.max())
    if hi - lo < 1e-6:
        return np.zeros_like(arr)
    return (arr - lo) / (hi - lo)
