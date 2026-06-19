"""Model inference service."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import timm
import torch
import torch.nn as nn

from ..config import CLASS_NAMES, MODEL_WEIGHTS, NUM_CLASSES, WEIGHTS_DIR

logger = logging.getLogger(__name__)

# Module-level cache for optimal threshold
_optimal_threshold: float | None = None


def _load_optimal_threshold() -> float:
    """Load the optimal classification threshold from train_config.json.

    Falls back to 0.5 if the file doesn't exist or doesn't contain the key.
    """
    global _optimal_threshold
    if _optimal_threshold is not None:
        return _optimal_threshold

    config_path = WEIGHTS_DIR / "train_config.json"
    if config_path.exists():
        try:
            cfg = json.loads(config_path.read_text(encoding="utf-8"))
            _optimal_threshold = cfg.get("optimal_threshold", 0.5)
            logger.info("Optimal threshold: %.2f", _optimal_threshold)
        except (json.JSONDecodeError, KeyError):
            _optimal_threshold = 0.5
    else:
        _optimal_threshold = 0.5
    return _optimal_threshold


def load_model(
    weights_path: str | Path = MODEL_WEIGHTS,
    device: str = "auto",
) -> tuple[nn.Module, torch.device]:
    """Load the trained EfficientNet-B3 model."""
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    dev = torch.device(device)
    weights_path = Path(weights_path)

    model = timm.create_model(
        "efficientnet_b3", pretrained=False, num_classes=NUM_CLASSES, in_chans=3
    )

    if not weights_path.exists():
        raise FileNotFoundError(f"Model weights not found at {weights_path}")

    state_dict = torch.load(str(weights_path), map_location=dev, weights_only=True)

    # Handle weights saved with head_dropout (Sequential classifier)
    # Keys are "classifier.1.weight" instead of "classifier.weight"
    if "classifier.1.weight" in state_dict and "classifier.weight" not in state_dict:
        in_features = model.classifier.in_features
        model.classifier = nn.Sequential(
            nn.Dropout(0.4),
            nn.Linear(in_features, NUM_CLASSES),
        )

    model.load_state_dict(state_dict)
    logger.info("Loaded weights from %s", weights_path)

    model.to(dev)
    model = model.to(memory_format=torch.channels_last)
    model.eval()
    # Don't call model.half() — autocast in predict() handles fp16 per-op,
    # keeping softmax/layernorm in fp32 to avoid NaN overflow.

    # Pre-load threshold so first request doesn't pay I/O cost
    _load_optimal_threshold()

    return model, dev


def predict(
    model: nn.Module,
    image_array: np.ndarray,
    device: torch.device,
) -> dict:
    """
    Run inference on a preprocessed image.

    Uses the optimal threshold from training (if available) instead of
    the default 0.5 argmax cutoff. This improves balanced accuracy on
    imbalanced medical datasets.

    Args:
        image_array: (224, 224) float32 array, normalized to [0, 1]

    Returns:
        dict with prediction, confidence, class_probabilities, threshold
    """
    # Match training pipeline exactly: float32 HxWx1 → CLAHE → Normalize → 3ch
    import albumentations as A

    img = image_array.copy().astype(np.float32)
    if img.ndim == 2:
        img = img[:, :, np.newaxis]  # HxWx1
    elif img.ndim == 3 and img.shape[0] in (1, 3):
        img = np.transpose(img, (1, 2, 0))  # CxHxW → HxWxC

    # CLAHE on float32 input (same as dataset.py which does float32/255.0 first)
    val_transform = A.Compose([
        A.CLAHE(clip_limit=(2, 4), tile_grid_size=(8, 8), p=1.0),
        A.Normalize(mean=0.5, std=0.5),
    ])
    result = val_transform(image=img)["image"]

    # To tensor: HxWxC → CxHxW
    tensor = torch.from_numpy(result).float()
    if tensor.ndim == 2:
        tensor = tensor.unsqueeze(0)
    elif tensor.ndim == 3 and tensor.shape[-1] in (1, 3):
        tensor = tensor.permute(2, 0, 1)
    # Repeat grayscale to 3ch
    if tensor.shape[0] == 1:
        tensor = tensor.repeat(3, 1, 1)
    tensor = tensor.unsqueeze(0).to(device, memory_format=torch.channels_last)

    with torch.inference_mode():
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            output = model(tensor)

    probs = torch.softmax(output.float(), dim=1).cpu().numpy()[0]

    # Use optimal threshold for classification decision
    threshold = _load_optimal_threshold()
    fibrosis_prob = float(probs[1])
    pred_idx = 1 if fibrosis_prob >= threshold else 0

    return {
        "prediction": CLASS_NAMES[pred_idx],
        "confidence": float(probs[pred_idx]),
        "class_probabilities": {
            name: float(prob) for name, prob in zip(CLASS_NAMES, probs)
        },
        "threshold": threshold,
    }
