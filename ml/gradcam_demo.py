"""
Standalone Grad-CAM visualization demo.

Usage:
  python gradcam_demo.py --weights ../backend/weights/best.pth --image sample.png
"""

import argparse

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image

from model import load_trained_model
from preprocess import preprocess_file

CLASS_NAMES = ["Normal", "Fibrosis"]


def generate_gradcam(
    model: torch.nn.Module,
    image_array: np.ndarray,
    device: torch.device,
) -> tuple[np.ndarray, int, float]:
    """
    Generate Grad-CAM heatmap for a preprocessed image.

    Returns: (heatmap_overlay, predicted_class, confidence)
    """
    # Prepare input tensor: (1, 3, 224, 224)
    img = image_array.copy()
    if img.ndim == 2:
        img = np.stack([img] * 3, axis=-1)
    elif img.ndim == 3 and img.shape[-1] == 1:
        img = np.repeat(img, 3, axis=-1)

    rgb_img = img.copy()  # Keep for overlay

    # Normalize like training
    tensor = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0).float()
    tensor = (tensor - 0.5) / 0.5  # same as Normalize(mean=0.5, std=0.5)
    tensor = tensor.to(device)

    # Get target layer (last feature block)
    if hasattr(model, "conv_head"):
        target_layers = [model.conv_head]
    elif hasattr(model, "features"):
        target_layers = [model.features[-1]]
    else:
        # Fallback for timm models
        blocks = list(model.blocks) if hasattr(model, "blocks") else []
        target_layers = [blocks[-1]] if blocks else [list(model.children())[-2]]

    # Generate Grad-CAM
    cam = GradCAM(model=model, target_layers=target_layers)
    grayscale_cam = cam(input_tensor=tensor)
    grayscale_cam = grayscale_cam[0]

    # Overlay on original image
    visualization = show_cam_on_image(rgb_img, grayscale_cam, use_rgb=True)

    # Get prediction
    with torch.no_grad():
        output = model(tensor)
        probs = torch.softmax(output, dim=1)
        pred_class = probs.argmax(dim=1).item()
        confidence = probs[0, pred_class].item()

    return visualization, pred_class, confidence


def main():
    parser = argparse.ArgumentParser(description="Grad-CAM visualization")
    parser.add_argument("--weights", required=True, help="Model weights path")
    parser.add_argument("--image", required=True, help="Input image or DICOM path")
    parser.add_argument("--output", default="gradcam_output.png", help="Output path")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_trained_model(args.weights, num_classes=2, device=str(device))

    image_array = preprocess_file(args.image)
    visualization, pred_class, confidence = generate_gradcam(model, image_array, device)

    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))

    axes[0].imshow(image_array, cmap="gray")
    axes[0].set_title("Original")
    axes[0].axis("off")

    axes[1].imshow(visualization)
    axes[1].set_title(f"Grad-CAM: {CLASS_NAMES[pred_class]} ({confidence:.1%})")
    axes[1].axis("off")

    fig.tight_layout()
    fig.savefig(args.output, dpi=150)
    plt.close()
    print(f"Prediction: {CLASS_NAMES[pred_class]} ({confidence:.1%})")
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
