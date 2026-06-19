"""
Evaluate a trained fibrosis classifier.

Generates: accuracy, precision, recall, F1, confusion matrix, ROC-AUC.
Supports custom threshold (from train_config.json) for optimal decision boundary.
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)
from torch.utils.data import DataLoader

from dataset import FibrosisDataset, val_transform
from model import load_trained_model

CLASS_NAMES = ["Normal", "Fibrosis"]


def evaluate(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    threshold: float = 0.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run inference and collect predictions.

    Args:
        threshold: Decision boundary for fibrosis class probability.
                   Values above this are classified as fibrosis.
    """
    all_labels = []
    all_preds = []
    all_probs = []

    model.eval()
    with torch.inference_mode():
        for images, labels in loader:
            images = images.to(device, memory_format=torch.channels_last)
            with torch.autocast(
                device_type=device.type, enabled=device.type == "cuda"
            ):
                outputs = model(images)

            probs = torch.softmax(outputs.float(), dim=1).cpu().numpy()
            # Use threshold instead of argmax for class decision
            fibrosis_probs = probs[:, 1]
            preds = (fibrosis_probs >= threshold).astype(int)

            all_labels.extend(labels.numpy())
            all_preds.extend(preds)
            all_probs.extend(fibrosis_probs)

    return np.array(all_labels), np.array(all_preds), np.array(all_probs)


def plot_confusion_matrix(labels: np.ndarray, preds: np.ndarray, output_path: str) -> None:
    cm = confusion_matrix(labels, preds)
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(CLASS_NAMES)
    ax.set_yticklabels(CLASS_NAMES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix")

    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=16)

    fig.colorbar(im)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close()
    print(f"Confusion matrix saved: {output_path}")


def plot_roc_curve(labels: np.ndarray, probs: np.ndarray, output_path: str) -> None:
    fpr, tpr, _ = roc_curve(labels, probs)
    auc = roc_auc_score(labels, probs)

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, label=f"AUC = {auc:.3f}", linewidth=2)
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close()
    print(f"ROC curve saved: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate fibrosis classifier")
    parser.add_argument("--weights", required=True, help="Path to model weights (.pth)")
    parser.add_argument("--data-dir", required=True, help="Test data directory")
    parser.add_argument("--output-dir", default="eval_results", help="Output directory")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Classification threshold (default: auto-detect from train_config.json)",
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Auto-detect optimal threshold from training config
    threshold = args.threshold
    if threshold is None:
        weights_dir = Path(args.weights).parent
        config_path = weights_dir / "train_config.json"
        if config_path.exists():
            train_cfg = json.loads(config_path.read_text(encoding="utf-8"))
            threshold = train_cfg.get("optimal_threshold", 0.5)
            print(f"Using optimal threshold from training: {threshold:.2f}")
        else:
            threshold = 0.5
            print("No train_config.json found, using default threshold: 0.5")

    model = load_trained_model(args.weights, num_classes=2, device=str(device))
    dataset = FibrosisDataset(args.data_dir, split="test", transform=val_transform)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=4)

    print(f"Evaluating on {len(dataset)} samples (threshold={threshold:.2f})...")
    labels, preds, probs = evaluate(model, loader, device, threshold=threshold)

    # Also get default threshold predictions for comparison
    preds_default = (probs >= 0.5).astype(int)

    # Metrics at optimal threshold
    acc = accuracy_score(labels, preds)
    balanced_acc = balanced_accuracy_score(labels, preds)
    report = classification_report(labels, preds, target_names=CLASS_NAMES)
    auc = roc_auc_score(labels, probs) if len(np.unique(labels)) > 1 else 0.0
    brier = brier_score_loss(labels, probs) if len(np.unique(labels)) > 1 else 0.0

    # Metrics at default 0.5
    acc_default = accuracy_score(labels, preds_default)
    balanced_acc_default = balanced_accuracy_score(labels, preds_default)

    print(f"\n{'='*50}")
    print(f"Results at threshold={threshold:.2f}:")
    print(f"  Accuracy:          {acc:.4f}")
    print(f"  Balanced Accuracy: {balanced_acc:.4f}")
    print(f"  ROC-AUC:           {auc:.4f}")
    print(f"  Brier Score:       {brier:.4f}")
    if abs(threshold - 0.5) > 0.01:
        print(f"\nComparison with default threshold (0.5):")
        print(f"  Accuracy:          {acc_default:.4f}")
        print(f"  Balanced Accuracy: {balanced_acc_default:.4f}")
    print(f"\n{report}")

    (output_dir / "metrics.json").write_text(
        json.dumps(
            {
                "threshold": threshold,
                "accuracy": acc,
                "balanced_accuracy": balanced_acc,
                "roc_auc": auc,
                "brier_score": brier,
                "accuracy_at_0.5": acc_default,
                "balanced_accuracy_at_0.5": balanced_acc_default,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # Plots
    plot_confusion_matrix(labels, preds, str(output_dir / "confusion_matrix.png"))
    if len(np.unique(labels)) > 1:
        plot_roc_curve(labels, probs, str(output_dir / "roc_curve.png"))

    print(f"\nResults saved to: {output_dir}/")


if __name__ == "__main__":
    main()
