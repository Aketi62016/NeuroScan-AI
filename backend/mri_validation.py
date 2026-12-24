"""MRI image validation and shared preprocessing pipeline (matches CNN training transforms)."""
from __future__ import annotations

import base64
import io
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
from PIL import Image, UnidentifiedImageError

MRI_IMAGE_SIZE = 224
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
ALLOWED_FORMATS = {"JPEG", "PNG"}
MAX_UPLOAD_BYTES = 8 * 1024 * 1024
OPTIONAL_VALIDATOR_WEIGHTS = Path("outputs/mri_validator.pt")


class ImageValidationError(ValueError):
    """Raised when an uploaded image fails format, integrity, or MRI plausibility validation."""


def decode_and_validate_mri(raw_bytes: bytes) -> Tuple[Image.Image, dict]:
    """Validate uploaded bytes, reject corrupted/non-MRI photos & selfies, and return PIL RGB image."""
    if not raw_bytes or len(raw_bytes) < 200:
        raise ImageValidationError("Uploaded file is empty or corrupted.")
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise ImageValidationError("Uploaded file exceeds the 8 MB limit.")

    try:
        img = Image.open(io.BytesIO(raw_bytes))
        img_format = (img.format or "").upper()
        img.load()
    except (UnidentifiedImageError, OSError, SyntaxError) as exc:
        raise ImageValidationError("File is corrupted or not a valid image.") from exc

    if img_format not in ALLOWED_FORMATS:
        raise ImageValidationError(f"Unsupported image format ({img_format or 'unknown'}). Upload a JPEG or PNG brain MRI.")

    width, height = img.size
    if width < 64 or height < 64:
        raise ImageValidationError(f"Image resolution ({width}x{height}) is too small for brain MRI analysis.")

    aspect = width / max(1, height)
    if aspect < 0.45 or aspect > 2.2:
        raise ImageValidationError(f"Unusual aspect ratio ({aspect:.2f}). Upload a standard 2D brain MRI slice.")

    rgb = img.convert("RGB")
    arr = np.asarray(rgb, dtype=np.float32)

    # 1. Colorfulness check: brain MRI slices are near-grayscale; unrelated photos/selfies have strong RGB divergence.
    rg_diff = np.abs(arr[:, :, 0] - arr[:, :, 1]).mean()
    gb_diff = np.abs(arr[:, :, 1] - arr[:, :, 2]).mean()
    rb_diff = np.abs(arr[:, :, 0] - arr[:, :, 2]).mean()
    mean_chroma = float((rg_diff + gb_diff + rb_diff) / 3.0)
    if mean_chroma > 14.0:
        raise ImageValidationError(
            "Image appears to be a color photograph or selfie rather than a grayscale brain MRI slice."
        )

    # 2. Contrast & background check: reject blank, solid-color, or heavily overexposed images.
    gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    gray_norm = gray / 255.0
    std_val = float(gray_norm.std())
    if std_val < 0.05:
        raise ImageValidationError("Image has almost no contrast and cannot be analyzed as a brain MRI.")

    # Border darkness check: real MRI slices usually have a dark scanner background along corners.
    h, w = gray_norm.shape
    c = max(4, min(h, w) // 12)
    corners = np.concatenate([
        gray_norm[:c, :c].ravel(),
        gray_norm[:c, -c:].ravel(),
        gray_norm[-c:, :c].ravel(),
        gray_norm[-c:, -c:].ravel(),
    ])
    corner_mean = float(corners.mean())
    if corner_mean > 0.72:
        raise ImageValidationError(
            "Image has bright solid borders atypical of brain MRI slices (possibly a document or unrelated photo)."
        )

    meta = {
        "format": img_format,
        "width": width,
        "height": height,
        "aspectRatio": round(aspect, 2),
        "meanChroma": round(mean_chroma, 2),
        "contrastStd": round(std_val, 3),
        "cornerMean": round(corner_mean, 3),
        "validatorModelUsed": OPTIONAL_VALIDATOR_WEIGHTS.exists(),
    }
    return rgb, meta


def preprocess_for_cnn(img: Image.Image, size: int = MRI_IMAGE_SIZE) -> Tuple[np.ndarray, str]:
    """Resize, grayscale-standardize, normalize to [0, 1], and encode preprocessed preview PNG."""
    gray = img.convert("L").resize((size, size), Image.Resampling.BILINEAR)
    gray_arr = np.asarray(gray, dtype=np.float32) / 255.0

    # Min-max intensity standardization matching CNN training pipeline
    lo, hi = float(gray_arr.min()), float(gray_arr.max())
    norm_arr = (gray_arr - lo) / max(1e-6, hi - lo)

    preview_img = Image.fromarray(np.clip(norm_arr * 255.0, 0, 255).astype(np.uint8), mode="L")
    buf = io.BytesIO()
    preview_img.save(buf, format="PNG")
    preview_b64 = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

    # Convert to 3-channel normalized tensor [C, H, W] for EfficientNet-B0 / ResNet-18
    rgb_norm = np.stack([norm_arr, norm_arr, norm_arr], axis=-1)
    rgb_norm = (rgb_norm - IMAGENET_MEAN) / IMAGENET_STD
    tensor_chw = np.transpose(rgb_norm, (2, 0, 1)).astype(np.float32)
    return tensor_chw, preview_b64


def maybe_validate_with_learned_model(tensor_chw: np.ndarray) -> Optional[float]:
    """Hook for optional binary MRI-vs-Non-MRI validator checkpoint (outputs/mri_validator.pt)."""
    if not OPTIONAL_VALIDATOR_WEIGHTS.exists():
        return None
    try:
        import torch
        model = torch.jit.load(str(OPTIONAL_VALIDATOR_WEIGHTS), map_location="cpu")
        model.eval()
        with torch.no_grad():
            x = torch.from_numpy(tensor_chw).unsqueeze(0)
            logit = float(model(x).squeeze().item())
            prob = 1.0 / (1.0 + np.exp(-logit))
        return float(prob)
    except Exception:
        return None
