"""NeuroScan AI — Secure Local FastAPI Classification Backend.

Provides REST endpoints for:
- MRI validation & preprocessing
- Locally trained PyTorch CNN brain tumor classification (Glioma, Meningioma, Pituitary, No Tumor)
- Genuine Grad-CAM heatmap generation from the trained CNN
- Saved real evaluation reports

Zero external generative AI APIs (no Gemini, no ChatGPT).
Protected analysis endpoints require the X-API-Key header matching NEUROSCAN_API_KEY.
"""
from __future__ import annotations

import base64
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from backend.mri_validation import (
    ImageValidationError,
    decode_and_validate_mri,
    maybe_validate_with_learned_model,
    preprocess_for_cnn,
)
from backend.security import get_configured_api_key, require_api_key

load_dotenv()

CNN_CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]
CNN_WEIGHTS_PATH = Path(os.environ.get("CNN_WEIGHTS_PATH", "outputs/cnn_best.pt"))
CNN_EVAL_PATH = Path("outputs/cnn_eval_report.json")
CNN_ARCH = os.environ.get("CNN_ARCH", "efficientnet_b0")

app = FastAPI(
    title="NeuroScan AI Classification API",
    version="2.0.0",
    description=(
        "Local Machine Learning and Deep Learning API for brain MRI validation, CNN classification "
        "(Glioma, Meningioma, Pituitary Tumor, No Tumor), and Grad-CAM explainability. "
        "Educational and research use only. No external generative AI APIs."
    ),
)

_raw_origins = os.environ.get("ALLOWED_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000")
_allowed_origins = [o.strip() for o in _raw_origins.split(",") if o.strip() and o.strip() != "*"]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_allowed_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "X-API-Key"],
)

_cnn_model = None
_cnn_arch_loaded = None


def _strip_data_url(b64: str) -> bytes:
    if "," in b64 and b64.strip().startswith("data:"):
        b64 = b64.split(",", 1)[1]
    try:
        return base64.b64decode(b64, validate=False)
    except Exception as exc:
        raise ImageValidationError("Invalid base64 image payload.") from exc


def _load_json(path: Path) -> Optional[dict]:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _load_cnn_model():
    global _cnn_model, _cnn_arch_loaded
    if not CNN_WEIGHTS_PATH.exists():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                f"Trained CNN model weights not found at {CNN_WEIGHTS_PATH}. "
                "Train the classifier with notebooks/NeuroScan_CNN_Training.ipynb and place cnn_best.pt in outputs/."
            ),
        )
    if _cnn_model is not None:
        return _cnn_model, _cnn_arch_loaded

    import torch
    from models.architectures import build_classifier

    checkpoint = torch.load(str(CNN_WEIGHTS_PATH), map_location="cpu")
    arch = checkpoint.get("arch", CNN_ARCH) if isinstance(checkpoint, dict) else CNN_ARCH
    state = checkpoint.get("model_state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint

    model = build_classifier(arch=arch, num_classes=len(CNN_CLASSES), pretrained=False)
    model.load_state_dict(state)
    model.eval()
    _cnn_model = model
    _cnn_arch_loaded = arch
    return _cnn_model, _cnn_arch_loaded


def _compute_cnn_and_gradcam(tensor_chw, model, arch: str):
    import numpy as np
    import torch
    from PIL import Image
    from explainability.gradcam import GradCAM

    x = torch.from_numpy(tensor_chw).unsqueeze(0).requires_grad_(True)
    if arch == "efficientnet_b0":
        target_layer = model.features[-1]
    elif arch == "resnet18":
        target_layer = model.layer4[-1]
    else:
        raise HTTPException(status_code=500, detail=f"Unsupported Grad-CAM architecture: {arch}")

    logits = model(x)
    probs = torch.softmax(logits, dim=1)[0].detach().cpu().numpy()
    best_idx = int(np.argmax(probs))
    prob_map = {CNN_CLASSES[i]: round(float(probs[i]), 4) for i in range(len(CNN_CLASSES))}
    confidence = float(probs[best_idx])
    sorted_p = np.sort(probs)[::-1]
    gap = float(sorted_p[0] - sorted_p[1]) if len(sorted_p) > 1 else 1.0
    is_uncertain = confidence < 0.60 or gap < 0.15

    cam_gen = GradCAM(model, target_layer)
    try:
        cam_map = cam_gen.generate(x, best_idx)
    finally:
        cam_gen.remove_hooks()

    cam_uint8 = np.clip(cam_map * 255.0, 0, 255).astype(np.uint8)
    cam_24 = np.asarray(Image.fromarray(cam_uint8).resize((24, 24), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    grid = [[round(float(v), 3) for v in row] for row in cam_24]
    py, px = np.unravel_index(int(np.argmax(cam_24)), cam_24.shape)
    anomaly_score = round(float(1.0 - prob_map["notumor"]), 4)

    return {
        "predictedClass": CNN_CLASSES[best_idx],
        "probabilities": prob_map,
        "confidence": round(confidence, 4),
        "anomalyScore": anomaly_score,
        "isFlaggedAbnormal": anomaly_score >= 0.5,
        "isUncertain": is_uncertain,
        "heatmapGrid": grid,
        "peakRegion": {
            "x": round((px + 0.5) / 24.0, 3),
            "y": round((py + 0.5) / 24.0, 3),
            "radius": 0.14,
            "intensity": round(float(cam_24[py, px]), 3),
            "quadrant": "Grad-CAM Peak Attention Region",
        },
        "explainabilityMethod": f"Grad-CAM ({arch} final conv layer)",
    }


class ImagePayload(BaseModel):
    imageBase64: str = Field(..., min_length=16, description="Base64-encoded JPEG or PNG MRI slice")
    fileName: Optional[str] = "upload.jpg"


@app.get("/health")
def health():
    return {
        "ok": True,
        "service": "neuroscan-ai-fastapi",
        "apiKeyConfigured": bool(get_configured_api_key()),
        "cnnWeightsPresent": CNN_WEIGHTS_PATH.exists(),
    }


@app.get("/api/v1/status")
def status_info():
    return {
        "apiKeyConfigured": bool(get_configured_api_key()),
        "cnn": {
            "weightsFile": str(CNN_WEIGHTS_PATH),
            "weightsPresent": CNN_WEIGHTS_PATH.exists(),
            "architecture": CNN_ARCH,
            "evalReport": _load_json(CNN_EVAL_PATH),
        },
    }


@app.get("/api/v1/metrics")
def metrics():
    return {
        "cnnEvalReport": _load_json(CNN_EVAL_PATH),
    }


@app.post("/api/v1/validate", dependencies=[Depends(require_api_key)])
def validate_mri(payload: ImagePayload):
    try:
        raw = _strip_data_url(payload.imageBase64)
        img, meta = decode_and_validate_mri(raw)
        tensor_chw, preview_b64 = preprocess_for_cnn(img)
        mri_prob = maybe_validate_with_learned_model(tensor_chw)
        if mri_prob is not None and mri_prob < 0.5:
            raise ImageValidationError(
                f"Trained MRI validator rejected this image (MRI probability {mri_prob:.2f}). Upload a valid brain MRI scan."
            )
        return {
            "valid": True,
            "metadata": meta,
            "mriProbability": round(mri_prob, 4) if mri_prob is not None else None,
            "preprocessedPreview": preview_b64,
        }
    except ImageValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/v1/classify", dependencies=[Depends(require_api_key)])
def classify_mri(payload: ImagePayload):
    try:
        raw = _strip_data_url(payload.imageBase64)
        img, meta = decode_and_validate_mri(raw)
        tensor_chw, preview_b64 = preprocess_for_cnn(img)
    except ImageValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    model, arch = _load_cnn_model()
    result = _compute_cnn_and_gradcam(tensor_chw, model, arch)
    return {
        "engineType": "cnn-gradcam",
        "modelName": f"PyTorch {arch}",
        "metadata": meta,
        "preprocessedPreview": preview_b64,
        **result,
    }


@app.post("/api/v1/analyze", dependencies=[Depends(require_api_key)])
def analyze_mri(payload: ImagePayload):
    """Combined endpoint: Validate -> Preprocess -> CNN Classification -> Grad-CAM."""
    try:
        raw = _strip_data_url(payload.imageBase64)
        img, meta = decode_and_validate_mri(raw)
        tensor_chw, preview_b64 = preprocess_for_cnn(img)
    except ImageValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    model, arch = _load_cnn_model()
    cls_res = _compute_cnn_and_gradcam(tensor_chw, model, arch)

    return {
        "analyzedAt": datetime.now(timezone.utc).isoformat(),
        "engineType": "cnn-gradcam",
        "modelName": f"PyTorch {arch}",
        "metadata": meta,
        "preprocessedPreview": preview_b64,
        "classification": cls_res,
    }
