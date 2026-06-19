"""
Training script for lung fibrosis binary classification.

Optimized for RTX 3050 6GB VRAM:
  - Mixed precision (fp16 on CUDA)
  - Gradient accumulation (effective bs=32)
  - Freeze backbone → train head → unfreeze top layers
  - BatchNorm freezing during fine-tuning (small physical batch)
  - Focal loss option for hard-example mining
  - AdamW + OneCycleLR
  - Early stopping
  - Optimal threshold tuning on validation set
  - channels_last memory format + torch.compile()
  - Reproducible seeds and resumable checkpoints
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.amp import GradScaler
from torch.utils.data import DataLoader

from dataset import FibrosisDataset, train_transform, val_transform
from model import (
    count_params,
    create_model,
    freeze_backbone,
    freeze_batchnorm,
    try_compile,
    unfreeze_top_n,
)

DEFAULTS = {
    "data_dir": "data/processed",
    "output_dir": "../backend/weights",
    "epochs_frozen": 10,
    "epochs_unfrozen": 30,
    "batch_size": 8,
    "accumulation_steps": 4,  # effective bs = 8 * 4 = 32
    "learning_rate": 1e-3,
    "lr_finetune": 1e-4,
    "weight_decay": 5e-2,
    "patience": 8,
    "unfreeze_blocks": 2,
    "label_smoothing": 0.1,
    "head_dropout": 0.4,
    "num_workers": 4,
    "seed": 42,
    "loss": "ce",  # "ce" (cross-entropy) or "focal"
    "focal_gamma": 2.0,
    "focal_alpha": 0.25,
    "mixup_alpha": 0.2,
    "compile": False,
}


class FocalLoss(nn.Module):
    """Focal Loss for addressing class imbalance and hard examples.

    Reduces the loss contribution from easy examples so the model focuses
    on difficult, misclassified samples. Particularly useful for medical
    imaging where the positive class is rare.

    Reference: Lin et al., "Focal Loss for Dense Object Detection", ICCV 2017
    """

    def __init__(
        self,
        gamma: float = 2.0,
        alpha: float | None = 0.25,
        weight: torch.Tensor | None = None,
        reduction: str = "mean",
    ):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.weight = weight
        self.reduction = reduction

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce_loss = F.cross_entropy(
            inputs, targets, weight=self.weight, reduction="none"
        )
        pt = torch.exp(-ce_loss)  # probability of correct class
        focal_term = (1.0 - pt) ** self.gamma * ce_loss

        if self.alpha is not None:
            alpha_t = torch.where(
                targets == 1,
                torch.tensor(self.alpha, device=inputs.device),
                torch.tensor(1.0 - self.alpha, device=inputs.device),
            )
            focal_term = alpha_t * focal_term

        if self.reduction == "mean":
            return focal_term.mean()
        elif self.reduction == "sum":
            return focal_term.sum()
        return focal_term


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % 2**32
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def mixup_batch(
    images: torch.Tensor,
    labels: torch.Tensor,
    alpha: float = 0.2,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """Mixup: blend pairs of images and return both label sets + lambda.

    Creates virtual training examples by taking convex combinations of
    pairs of images and their labels. Proven regularizer for small datasets.
    Reference: Zhang et al., "mixup: Beyond Empirical Risk Minimization", ICLR 2018
    """
    lam = np.random.beta(alpha, alpha) if alpha > 0 else 1.0
    batch_size = images.size(0)
    index = torch.randperm(batch_size, device=images.device)
    mixed = lam * images + (1.0 - lam) * images[index]
    return mixed, labels, labels[index], lam


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: GradScaler,
    accumulation_steps: int,
    device: torch.device,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
    mixup_alpha: float = 0.0,
    max_grad_norm: float = 1.0,
    freeze_bn: bool = False,
) -> float:
    model.train()
    if freeze_bn:
        # Re-freeze BN AFTER model.train() — otherwise .train() overrides it
        freeze_batchnorm(model)
    total_loss = 0.0
    optimizer.zero_grad()
    autocast_enabled = device.type == "cuda"
    num_batches = len(loader)
    use_mixup = mixup_alpha > 0

    for batch_index, (images, labels) in enumerate(loader):
        images = images.to(device, memory_format=torch.channels_last)
        labels = labels.to(device)

        if use_mixup:
            images, labels_a, labels_b, lam = mixup_batch(images, labels, mixup_alpha)
        with torch.autocast(device_type=device.type, enabled=autocast_enabled):
            outputs = model(images)
            if use_mixup:
                loss = (
                    lam * criterion(outputs, labels_a)
                    + (1.0 - lam) * criterion(outputs, labels_b)
                ) / accumulation_steps
            else:
                loss = criterion(outputs, labels) / accumulation_steps

        scaler.scale(loss).backward()

        should_step = (
            (batch_index + 1) % accumulation_steps == 0
            or (batch_index + 1) == num_batches
        )
        if should_step:
            # Unscale before clipping so grad norms are in fp32
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()
            if scheduler is not None:
                scheduler.step()

        total_loss += loss.item() * accumulation_steps

    return total_loss / len(loader)


def validate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float, np.ndarray, np.ndarray]:
    """Validate and return loss, accuracy, all labels, and fibrosis probabilities."""
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    all_labels: list[int] = []
    all_probs: list[float] = []
    autocast_enabled = device.type == "cuda"

    with torch.inference_mode():
        for images, labels in loader:
            images = images.to(device, memory_format=torch.channels_last)
            labels = labels.to(device)

            with torch.autocast(device_type=device.type, enabled=autocast_enabled):
                outputs = model(images)
                loss = criterion(outputs, labels)

            total_loss += loss.item()
            probs = torch.softmax(outputs.float(), dim=1)
            preds = probs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

            all_labels.extend(labels.cpu().tolist())
            all_probs.extend(probs[:, 1].cpu().tolist())

    avg_loss = total_loss / len(loader)
    accuracy = correct / total if total > 0 else 0.0
    return avg_loss, accuracy, np.array(all_labels), np.array(all_probs)


def build_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: GradScaler,
    epoch: int,
    best_val_acc: float,
    config: dict,
) -> dict:
    return {
        "epoch": epoch,
        "best_val_accuracy": best_val_acc,
        "config": config,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
    }


def find_optimal_threshold(
    labels: np.ndarray,
    probs: np.ndarray,
    metric: str = "youden",
) -> tuple[float, float]:
    """Find the optimal classification threshold on the validation set.

    Instead of using the default 0.5 cutoff, sweeps thresholds and picks the
    one that maximizes Youden's J statistic (sensitivity + specificity - 1).
    This is critical for imbalanced medical datasets.

    Returns: (best_threshold, best_score)
    """
    from sklearn.metrics import balanced_accuracy_score

    best_threshold = 0.5
    best_score = 0.0

    for threshold in np.arange(0.1, 0.9, 0.01):
        preds = (probs >= threshold).astype(int)
        score = balanced_accuracy_score(labels, preds)
        if score > best_score:
            best_score = score
            best_threshold = float(threshold)

    return best_threshold, best_score


def train(config: dict) -> None:
    seed_everything(config["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    data_dir = Path(config["data_dir"])
    train_dir = data_dir / "train" if (data_dir / "train").exists() else data_dir
    val_dir = data_dir / "val" if (data_dir / "val").exists() else data_dir

    train_dataset = FibrosisDataset(
        str(train_dir), split="train", transform=train_transform
    )
    val_dataset = FibrosisDataset(str(val_dir), split="val", transform=val_transform)

    if len(train_dataset) == 0:
        print(f"ERROR: No training data found in {train_dir}")
        print(f"Expected: {train_dir}/fibrosis/ and {train_dir}/normal/ with images")
        print("Run 'python prepare_data.py' first.")
        return

    generator = torch.Generator()
    generator.manual_seed(config["seed"])
    use_persistent_workers = config["num_workers"] > 0

    train_loader = DataLoader(
        train_dataset,
        batch_size=config["batch_size"],
        shuffle=True,
        num_workers=config["num_workers"],
        pin_memory=device.type == "cuda",
        persistent_workers=use_persistent_workers,
        worker_init_fn=seed_worker,
        generator=generator,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config["batch_size"],
        shuffle=False,
        num_workers=config["num_workers"],
        pin_memory=device.type == "cuda",
        persistent_workers=use_persistent_workers,
        worker_init_fn=seed_worker,
        generator=generator,
    )

    model = create_model(
        num_classes=2,
        pretrained=True,
        channels_last=True,
        head_dropout=config.get("head_dropout", 0.0),
    )
    model.to(device)
    if config.get("compile", False):
        model = try_compile(model)
    print(f"Model params: {count_params(model)}")

    # --- Loss function selection ---
    class_counts = [0, 0]
    for _, label in train_dataset.samples:
        class_counts[label] += 1
    if all(count > 0 for count in class_counts):
        total = sum(class_counts)
        weights = torch.tensor(
            [total / (2 * count) for count in class_counts],
            dtype=torch.float32,
        ).to(device)
        print(f"Class counts: normal={class_counts[0]}, fibrosis={class_counts[1]}")
        print(f"Class weights: {weights.tolist()}")
    else:
        weights = None

    loss_type = config.get("loss", "ce")
    label_smoothing = config.get("label_smoothing", 0.0)
    if loss_type == "focal":
        criterion = FocalLoss(
            gamma=config.get("focal_gamma", 2.0),
            alpha=config.get("focal_alpha", 0.25),
            weight=weights,
        )
        print(
            f"Loss: Focal (gamma={config.get('focal_gamma', 2.0)}, "
            f"alpha={config.get('focal_alpha', 0.25)})"
        )
    else:
        criterion = nn.CrossEntropyLoss(
            weight=weights, label_smoothing=label_smoothing
        )
        print(f"Loss: Weighted CrossEntropy (label_smoothing={label_smoothing})")

    scaler = GradScaler(device.type, enabled=device.type == "cuda")
    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    steps_per_epoch = math.ceil(len(train_loader) / config["accumulation_steps"])

    best_val_acc = 0.0
    patience_counter = 0

    # ===== Phase 1: Train classifier head (backbone frozen) =====
    print("\n=== Phase 1: Training classifier head (backbone frozen) ===")
    freeze_backbone(model)
    print(f"Trainable params: {count_params(model)}")

    optimizer = torch.optim.AdamW(
        filter(lambda parameter: parameter.requires_grad, model.parameters()),
        lr=config["learning_rate"],
        weight_decay=config["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=config["learning_rate"],
        epochs=config["epochs_frozen"],
        steps_per_epoch=steps_per_epoch,
    )

    mixup = config.get("mixup_alpha", 0.0)
    if mixup > 0:
        print(f"Mixup: alpha={mixup}")

    for epoch in range(config["epochs_frozen"]):
        started_at = time.time()
        train_loss = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            scaler,
            config["accumulation_steps"],
            device,
            scheduler=scheduler,
            mixup_alpha=mixup,
        )
        val_loss, val_acc, _, _ = validate(model, val_loader, criterion, device)
        elapsed = time.time() - started_at

        print(
            f"  Epoch {epoch + 1}/{config['epochs_frozen']} | "
            f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_acc:.4f} | Time: {elapsed:.1f}s"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), output_dir / "best.pth")
            torch.save(
                build_checkpoint(
                    model,
                    optimizer,
                    scheduler,
                    scaler,
                    epoch + 1,
                    best_val_acc,
                    config,
                ),
                output_dir / "best_checkpoint.pt",
            )
            patience_counter = 0
        else:
            patience_counter += 1

    # ===== Phase 2: Fine-tune top layers with frozen BatchNorm =====
    # Reload best Phase 1 weights so we start from the peak, not the last epoch
    print("\n  Loading best Phase 1 weights...")
    best_phase1 = torch.load(output_dir / "best.pth", map_location=device, weights_only=True)
    model.load_state_dict(best_phase1)

    n_blocks = config.get("unfreeze_blocks", 2)
    print(f"\n=== Phase 2: Fine-tuning top {n_blocks} blocks (BatchNorm frozen) ===")
    unfreeze_top_n(model, n=n_blocks)
    freeze_batchnorm(model)  # Keep BN in eval mode — physical bs=8 is too small
    print(f"Trainable params: {count_params(model)}")

    optimizer = torch.optim.AdamW(
        filter(lambda parameter: parameter.requires_grad, model.parameters()),
        lr=config["lr_finetune"],
        weight_decay=config["weight_decay"],
    )
    # CosineAnnealing — no warmup ramp, starts at full LR immediately
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=config["epochs_unfrozen"] * steps_per_epoch,
        eta_min=config["lr_finetune"] * 0.01,
    )
    patience_counter = 0

    for epoch in range(config["epochs_unfrozen"]):
        started_at = time.time()
        train_loss = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            scaler,
            config["accumulation_steps"],
            device,
            scheduler=scheduler,
            mixup_alpha=mixup,
            freeze_bn=True,
        )
        val_loss, val_acc, val_labels, val_probs = validate(
            model, val_loader, criterion, device
        )
        elapsed = time.time() - started_at

        print(
            f"  Epoch {epoch + 1}/{config['epochs_unfrozen']} | "
            f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_acc:.4f} | Time: {elapsed:.1f}s"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), output_dir / "best.pth")
            torch.save(
                build_checkpoint(
                    model,
                    optimizer,
                    scheduler,
                    scaler,
                    config["epochs_frozen"] + epoch + 1,
                    best_val_acc,
                    config,
                ),
                output_dir / "best_checkpoint.pt",
            )
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= config["patience"]:
                print(f"  Early stopping at epoch {epoch + 1}")
                break

    # ===== Optimal threshold tuning =====
    print("\n=== Threshold Tuning ===")
    best_state = torch.load(output_dir / "best.pth", map_location=device, weights_only=True)
    model.load_state_dict(best_state)
    _, _, val_labels, val_probs = validate(model, val_loader, criterion, device)
    opt_threshold, opt_balanced_acc = find_optimal_threshold(val_labels, val_probs)
    print(f"  Default threshold (0.5)  → Val Acc: {best_val_acc:.4f}")
    print(f"  Optimal threshold ({opt_threshold:.2f}) → Balanced Acc: {opt_balanced_acc:.4f}")

    # Save final + config
    torch.save(model.state_dict(), output_dir / "final.pth")
    torch.save(
        build_checkpoint(
            model,
            optimizer,
            scheduler,
            scaler,
            config["epochs_frozen"] + config["epochs_unfrozen"],
            best_val_acc,
            config,
        ),
        output_dir / "final_checkpoint.pt",
    )
    with open(output_dir / "train_config.json", "w", encoding="utf-8") as handle:
        json.dump(
            {
                **config,
                "best_val_accuracy": best_val_acc,
                "optimal_threshold": opt_threshold,
                "optimal_balanced_accuracy": opt_balanced_acc,
            },
            handle,
            indent=2,
        )

    print(f"\nTraining complete. Best val accuracy: {best_val_acc:.4f}")
    print(f"Optimal threshold: {opt_threshold:.2f} (balanced acc: {opt_balanced_acc:.4f})")
    print(f"Weights saved to: {output_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train fibrosis classifier")
    parser.add_argument("--data-dir", default=DEFAULTS["data_dir"])
    parser.add_argument("--output-dir", default=DEFAULTS["output_dir"])
    parser.add_argument("--epochs-frozen", type=int, default=DEFAULTS["epochs_frozen"])
    parser.add_argument(
        "--epochs-unfrozen", type=int, default=DEFAULTS["epochs_unfrozen"]
    )
    parser.add_argument("--batch-size", type=int, default=DEFAULTS["batch_size"])
    parser.add_argument("--lr", type=float, default=DEFAULTS["learning_rate"])
    parser.add_argument("--patience", type=int, default=DEFAULTS["patience"])
    parser.add_argument("--num-workers", type=int, default=DEFAULTS["num_workers"])
    parser.add_argument(
        "--loss",
        choices=["ce", "focal"],
        default=DEFAULTS["loss"],
        help="Loss function: cross-entropy (ce) or focal loss (focal)",
    )
    parser.add_argument(
        "--no-compile",
        action="store_true",
        help="Disable torch.compile()",
    )
    args = parser.parse_args()

    config = {**DEFAULTS}
    config["data_dir"] = args.data_dir
    config["output_dir"] = args.output_dir
    config["epochs_frozen"] = args.epochs_frozen
    config["epochs_unfrozen"] = args.epochs_unfrozen
    config["batch_size"] = args.batch_size
    config["learning_rate"] = args.lr
    config["patience"] = args.patience
    config["num_workers"] = args.num_workers
    config["loss"] = args.loss
    config["compile"] = DEFAULTS["compile"] and not args.no_compile

    train(config)


if __name__ == "__main__":
    main()
