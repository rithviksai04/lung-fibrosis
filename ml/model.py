"""
EfficientNet-B3 model for binary lung fibrosis classification.

Uses `timm` for pretrained weights. Designed for RTX 3050 6GB VRAM:
  - fp16 support
  - Freeze/unfreeze for transfer learning
  - BatchNorm freezing for small-batch fine-tuning
  - channels_last memory format for faster convolutions
  - torch.compile() when available
  - ~12M params, ~2.5GB VRAM at train bs=8
"""

from __future__ import annotations

import timm
import torch
import torch.nn as nn


def create_model(
    num_classes: int = 2,
    pretrained: bool = True,
    model_name: str = "efficientnet_b3",
    channels_last: bool = True,
    head_dropout: float = 0.0,
) -> nn.Module:
    """Create EfficientNet-B3 with custom classification head.

    Args:
        head_dropout: Dropout rate before final classifier. Critical for
                      small datasets (<5K images) to prevent overfitting.
    """
    model = timm.create_model(
        model_name,
        pretrained=pretrained,
        num_classes=num_classes,
        in_chans=3,
    )

    # Replace classifier with dropout → linear if dropout > 0
    if head_dropout > 0:
        in_features = model.classifier.in_features
        model.classifier = nn.Sequential(
            nn.Dropout(head_dropout),
            nn.Linear(in_features, num_classes),
        )

    if channels_last:
        model = model.to(memory_format=torch.channels_last)
    return model


def freeze_backbone(model: nn.Module) -> None:
    """Freeze all layers except the classifier head."""
    for param in model.parameters():
        param.requires_grad = False
    for param in model.classifier.parameters():
        param.requires_grad = True


def freeze_batchnorm(model: nn.Module) -> None:
    """Fully freeze all BatchNorm layers: eval mode + no grad on gamma/beta.

    Critical when physical batch size is small (e.g. 8) during fine-tuning.
    - .eval() → uses running_mean/var from pretraining instead of batch stats
    - requires_grad=False on weight/bias → prevents gradient updates to
      the affine parameters (gamma/beta), keeping them at pretrained values
    """
    for module in model.modules():
        if isinstance(module, (nn.BatchNorm2d, nn.SyncBatchNorm)):
            module.eval()
            module.weight.requires_grad_(False)
            module.bias.requires_grad_(False)


def unfreeze_top_n(model: nn.Module, n: int = 2) -> None:
    """Unfreeze the last N blocks of the backbone for fine-tuning."""
    # First freeze everything
    for param in model.parameters():
        param.requires_grad = False

    # Always unfreeze classifier
    for param in model.classifier.parameters():
        param.requires_grad = True

    # Unfreeze last N blocks
    blocks = list(model.blocks) if hasattr(model, "blocks") else []
    for block in blocks[-n:]:
        for param in block.parameters():
            param.requires_grad = True


def try_compile(model: nn.Module) -> nn.Module:
    """Apply torch.compile() for faster training/inference if available.

    Falls back silently on PyTorch < 2.0 or if dynamo is unsupported.
    """
    if hasattr(torch, "compile"):
        try:
            model = torch.compile(model)
            print("  torch.compile() enabled")
        except Exception as exc:
            print(f"  torch.compile() skipped: {exc}")
    return model


def count_params(model: nn.Module) -> dict:
    """Count total and trainable parameters."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "total": total,
        "trainable": trainable,
        "frozen": total - trainable,
        "total_millions": f"{total / 1e6:.1f}M",
        "trainable_millions": f"{trainable / 1e6:.1f}M",
    }


def load_trained_model(
    weights_path: str,
    num_classes: int = 2,
    device: str = "cuda",
    channels_last: bool = True,
) -> nn.Module:
    """Load a trained model for inference."""
    model = create_model(
        num_classes=num_classes, pretrained=False, channels_last=channels_last
    )
    checkpoint = torch.load(weights_path, map_location=device, weights_only=True)
    state_dict = checkpoint
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]

    # Handle weights saved with head_dropout (Sequential classifier)
    # Keys are "classifier.1.weight" instead of "classifier.weight"
    if "classifier.1.weight" in state_dict and "classifier.weight" not in state_dict:
        in_features = model.classifier.in_features
        model.classifier = nn.Sequential(
            nn.Dropout(0.4),
            nn.Linear(in_features, num_classes),
        )

    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model
