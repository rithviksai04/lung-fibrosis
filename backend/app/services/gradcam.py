"""Grad-CAM heatmap generation service."""

from __future__ import annotations

import albumentations as A
import numpy as np
import torch
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image


def get_target_layers(model: torch.nn.Module) -> list:
    """Get the appropriate target layer for Grad-CAM."""
    if hasattr(model, "conv_head"):
        return [model.conv_head]
    if hasattr(model, "features"):
        return [model.features[-1]]
    blocks = list(model.blocks) if hasattr(model, "blocks") else []
    if blocks:
        return [blocks[-1]]
    return [list(model.children())[-2]]


def generate_heatmap(
    model: torch.nn.Module,
    image_array: np.ndarray,
    device: torch.device,
) -> tuple[np.ndarray, int, float]:
    """
    Generate Grad-CAM overlay for a preprocessed image.

    Uses the same CLAHE + Normalize pipeline as inference.py to ensure
    the heatmap reflects what the model actually sees.

    Returns: (overlay_rgb uint8 array, predicted_class, confidence)
    """
    img = image_array.copy().astype(np.float32)
    if img.ndim == 2:
        img = img[:, :, np.newaxis]  # HxWx1
    elif img.ndim == 3 and img.shape[0] in (1, 3):
        img = np.transpose(img, (1, 2, 0))  # CxHxW → HxWxC

    # Make 3-channel for rgb overlay
    if img.shape[-1] == 1:
        img = np.repeat(img, 3, axis=-1)

    # Keep a copy for the overlay (before CLAHE/normalize)
    rgb_img = img.copy()

    # Match training/inference preprocessing exactly: CLAHE on float32 + Normalize
    val_transform = A.Compose([
        A.CLAHE(clip_limit=(2, 4), tile_grid_size=(8, 8), p=1.0),
        A.Normalize(mean=0.5, std=0.5),
    ])
    processed = val_transform(image=img)["image"]

    # To tensor: HxWxC → CxHxW
    tensor = torch.from_numpy(processed).float()
    if tensor.ndim == 2:
        tensor = tensor.unsqueeze(0)
    elif tensor.ndim == 3 and tensor.shape[-1] in (1, 3):
        tensor = tensor.permute(2, 0, 1)
    if tensor.shape[0] == 1:
        tensor = tensor.repeat(3, 1, 1)
    tensor = tensor.unsqueeze(0).to(device, memory_format=torch.channels_last)

    # Model stays in float32 (autocast handles fp16 during inference)
    target_layers = get_target_layers(model)
    cam = GradCAM(model=model, target_layers=target_layers)
    grayscale_cam = cam(input_tensor=tensor.float())[0]

    visualization = show_cam_on_image(rgb_img, grayscale_cam, use_rgb=True)

    # Get prediction
    with torch.inference_mode():
        output = model(tensor.float())
        probs = torch.softmax(output, dim=1)
        pred_class = probs.argmax(dim=1).item()
        confidence = probs[0, pred_class].item()

    return visualization, pred_class, confidence


def save_heatmap(visualization: np.ndarray, output_path: str) -> None:
    """Save heatmap overlay as PNG."""
    Image.fromarray(visualization).save(output_path)
