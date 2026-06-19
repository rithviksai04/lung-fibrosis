"""
Prepare ChestX-ray14 data for binary fibrosis classification.

Reads the NIH labels CSV from ~/datasets/chest-xray14/ (shared dataset),
filters for "Fibrosis" (positive) and "No Finding" (negative),
resizes images and splits into train/val/test with balanced classes.

Usage:
  python prepare_data.py
  python prepare_data.py --max-normal 3000
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from PIL import Image
from tqdm import tqdm

DATA_DIR = Path.home() / "datasets" / "chest-xray14"
OUTPUT_DIR = Path(__file__).parent / "data" / "processed"
IMG_SIZE = 224
DISEASE = "Fibrosis"

TRAIN_RATIO = 0.7
VAL_RATIO = 0.15
TEST_RATIO = 0.15


@dataclass(frozen=True)
class SampleRecord:
    filename: str
    patient_id: str


def find_labels_csv() -> Path:
    """Find the labels CSV file."""
    for name in ["Data_Entry_2017.csv", "Data_Entry_2017_v2020.csv"]:
        path = DATA_DIR / name
        if path.exists():
            return path
    csvs = list(DATA_DIR.glob("Data_Entry*.csv"))
    if csvs:
        return csvs[0]
    raise FileNotFoundError(
        f"Labels CSV not found in {DATA_DIR}.\n"
        "Run 'python download_data.py' first."
    )


def find_images_dir() -> Path:
    """Find the images directory."""
    candidates = [DATA_DIR / "images"]
    for subdir in sorted(DATA_DIR.glob("images_*")):
        inner = subdir / "images"
        if inner.exists():
            candidates.append(inner)

    for candidate in candidates:
        if candidate.exists() and any(candidate.glob("*.png")):
            return candidate

    for path in DATA_DIR.rglob("*.png"):
        return path.parent

    raise FileNotFoundError(
        f"No PNG images found under {DATA_DIR}.\n"
        "Run 'python download_data.py' first."
    )


def parse_labels(csv_path: Path) -> tuple[list[SampleRecord], list[SampleRecord]]:
    """Parse ChestX-ray14 labels CSV into fibrosis/normal sample records."""
    fibrosis: list[SampleRecord] = []
    normal: list[SampleRecord] = []

    with open(csv_path, "r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            filename = (row.get("Image Index") or "").strip()
            labels = (row.get("Finding Labels") or "").strip()
            patient_id = (row.get("Patient ID") or "").strip()

            if not filename or not patient_id:
                continue

            record = SampleRecord(filename=filename, patient_id=patient_id)
            if DISEASE in labels:
                fibrosis.append(record)
            elif labels == "No Finding":
                normal.append(record)

    return fibrosis, normal


def group_by_patient(samples: list[SampleRecord]) -> dict[str, list[SampleRecord]]:
    grouped: dict[str, list[SampleRecord]] = defaultdict(list)
    for sample in samples:
        grouped[sample.patient_id].append(sample)
    return grouped


def limit_by_patient_count(samples: list[SampleRecord], max_images: int) -> list[SampleRecord]:
    groups = group_by_patient(samples)
    patient_ids = list(groups)
    random.shuffle(patient_ids)

    selected: list[SampleRecord] = []
    for patient_id in patient_ids:
        selected.extend(groups[patient_id])
        if len(selected) >= max_images:
            break
    return selected


def split_patient_groups(
    samples: list[SampleRecord],
) -> tuple[list[SampleRecord], list[SampleRecord], list[SampleRecord]]:
    groups = group_by_patient(samples)
    patient_ids = list(groups)
    random.shuffle(patient_ids)

    n = len(patient_ids)
    train_end = int(n * TRAIN_RATIO)
    val_end = train_end + int(n * VAL_RATIO)

    def flatten(selected_ids: list[str]) -> list[SampleRecord]:
        flattened: list[SampleRecord] = []
        for patient_id in selected_ids:
            flattened.extend(groups[patient_id])
        return flattened

    return (
        flatten(patient_ids[:train_end]),
        flatten(patient_ids[train_end:val_end]),
        flatten(patient_ids[val_end:]),
    )


def resize_and_save(src: Path, dst: Path) -> bool:
    """Resize image to 224x224 grayscale and save as PNG."""
    try:
        image = Image.open(src).convert("L")
        image = image.resize((IMG_SIZE, IMG_SIZE), Image.LANCZOS)
        image.save(dst)
        return True
    except Exception as exc:
        print(f"  Failed: {src.name} — {exc}")
        return False


def prepare(
    output_dir: Path,
    max_normal: int | None = None,
    seed: int = 42,
) -> None:
    """Main preparation pipeline with patient-level splitting."""
    random.seed(seed)

    print(f"=== Preparing dataset: Fibrosis vs Normal ===\n")
    print("=== Step 1: Finding labels and images ===")
    csv_path = find_labels_csv()
    images_dir = find_images_dir()
    print(f"  Labels CSV: {csv_path}")
    print(f"  Images dir: {images_dir}")

    print("\n=== Step 2: Parsing labels ===")
    fibrosis_samples, normal_samples = parse_labels(csv_path)
    print(f"  Fibrosis images (in CSV): {len(fibrosis_samples)}")
    print(f"  Normal images (in CSV):   {len(normal_samples)}")

    print("\n=== Step 3: Checking which images exist on disk ===")
    fibrosis_available = [
        s for s in fibrosis_samples if (images_dir / s.filename).exists()
    ]
    normal_available = [
        s for s in normal_samples if (images_dir / s.filename).exists()
    ]
    print(f"  Fibrosis available: {len(fibrosis_available)}")
    print(f"  Normal available:   {len(normal_available)}")
    print(f"  Fibrosis patients:  {len(group_by_patient(fibrosis_available))}")
    print(f"  Normal patients:    {len(group_by_patient(normal_available))}")

    if not fibrosis_available:
        print("\nERROR: No Fibrosis images found on disk!")
        print(
            "Download the full dataset:\n"
            "  kaggle datasets download -d nih-chest-xrays/data -p ~/datasets/chest-xray14"
        )
        return

    if not normal_available:
        print("\nERROR: No normal images found on disk!")
        return

    max_per_class = max_normal or len(fibrosis_available) * 3
    if len(normal_available) > max_per_class:
        normal_available = limit_by_patient_count(normal_available, max_per_class)
        print(
            f"\n  Balanced: using {len(normal_available)} normal samples "
            f"(capped at {max_per_class})"
        )

    print("\n=== Step 4: Splitting into train/val/test (patient-level) ===")
    fib_train, fib_val, fib_test = split_patient_groups(fibrosis_available)
    nor_train, nor_val, nor_test = split_patient_groups(normal_available)

    splits = {
        "train": {
            "fibrosis": [s.filename for s in fib_train],
            "normal": [s.filename for s in nor_train],
        },
        "val": {
            "fibrosis": [s.filename for s in fib_val],
            "normal": [s.filename for s in nor_val],
        },
        "test": {
            "fibrosis": [s.filename for s in fib_test],
            "normal": [s.filename for s in nor_test],
        },
    }

    for split_name, classes in splits.items():
        for class_name, files in classes.items():
            print(f"  {split_name}/{class_name}: {len(files)} images")

    print("\n=== Step 5: Resizing and copying images ===")
    if output_dir.exists():
        shutil.rmtree(output_dir)

    total_copied = 0
    total_failed = 0

    for split_name, classes in splits.items():
        for class_name, files in classes.items():
            dest_dir = output_dir / split_name / class_name
            dest_dir.mkdir(parents=True, exist_ok=True)

            for filename in tqdm(files, desc=f"  {split_name}/{class_name}"):
                src = images_dir / filename
                dst = dest_dir / filename
                if resize_and_save(src, dst):
                    total_copied += 1
                else:
                    total_failed += 1

    print(f"\n{'=' * 50}")
    print("DONE!")
    print(f"  Output:   {output_dir}")
    print(f"  Total:    {total_copied} images (failed: {total_failed})")
    print()
    for split_name in ["train", "val", "test"]:
        split_dir = output_dir / split_name
        fib_count = len(list((split_dir / "fibrosis").glob("*.png")))
        nor_count = len(list((split_dir / "normal").glob("*.png")))
        print(f"  {split_name}: {fib_count} fibrosis + {nor_count} normal = {fib_count + nor_count}")

    manifest = {
        "seed": seed,
        "train_ratio": TRAIN_RATIO,
        "val_ratio": VAL_RATIO,
        "test_ratio": TEST_RATIO,
        "fibrosis_patients": len(group_by_patient(fibrosis_available)),
        "normal_patients": len(group_by_patient(normal_available)),
    }
    (output_dir / "split_manifest.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )
    print()
    print(f"Next step: python train.py")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare ChestX-ray14 data for fibrosis binary classification",
    )
    parser.add_argument(
        "--max-normal",
        type=int,
        default=None,
        help="Max normal samples (default: 2x fibrosis count)",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    prepare(
        output_dir=OUTPUT_DIR,
        max_normal=args.max_normal,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
