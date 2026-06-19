"""
Download NIH ChestX-ray14 dataset for lung fibrosis detection.

112K chest X-rays with 14 disease labels including "Fibrosis" and "No Finding".
Full dataset is ~42GB. Downloads as a single ZIP from Kaggle.

Prerequisites:
  1. pip install kaggle
  2. Place kaggle.json in ~/.kaggle/kaggle.json
     (Get it from: https://www.kaggle.com/settings → "Create New Token")

Usage:
  python download_data.py            # Download full dataset (~42GB)
  python download_data.py --csv-only # Download only the labels CSV (quick, ~8MB)
"""

import argparse
import subprocess
import sys
from pathlib import Path

DATA_DIR = Path.home() / "datasets" / "chest-xray14"
DATASET_SLUG = "nih-chest-xrays/data"


def check_kaggle():
    """Verify kaggle CLI is installed and authenticated."""
    result = subprocess.run(["kaggle", "--version"], capture_output=True, text=True)
    if result.returncode != 0:
        print("ERROR: kaggle CLI not found.", file=sys.stderr)
        print("  Fix: pip install kaggle", file=sys.stderr)
        sys.exit(1)

    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    if not kaggle_json.exists():
        print("ERROR: Kaggle API key not found at ~/.kaggle/kaggle.json", file=sys.stderr)
        print("  1. Go to https://www.kaggle.com/settings", file=sys.stderr)
        print("  2. Click 'Create New Token' → downloads kaggle.json", file=sys.stderr)
        print("  3. mkdir -p ~/.kaggle && mv ~/Downloads/kaggle.json ~/.kaggle/", file=sys.stderr)
        print("  4. chmod 600 ~/.kaggle/kaggle.json", file=sys.stderr)
        sys.exit(1)

    print("Kaggle CLI: OK")


def download_csv_only():
    """Download just the labels CSV (~8MB). Quick way to inspect the dataset."""
    check_kaggle()
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    csv_path = DATA_DIR / "Data_Entry_2017.csv"
    if csv_path.exists():
        print(f"Labels CSV already exists: {csv_path}")
        return csv_path

    print("Downloading labels CSV...")
    cmd = [
        "kaggle", "datasets", "download",
        "-d", DATASET_SLUG,
        "-f", "Data_Entry_2017.csv",
        "-p", str(DATA_DIR),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"Error: {result.stderr}", file=sys.stderr)
        sys.exit(1)

    # Unzip if needed
    for zf in DATA_DIR.glob("*.zip"):
        subprocess.run(["unzip", "-o", "-q", str(zf), "-d", str(DATA_DIR)])
        zf.unlink()

    print(f"Labels CSV: {csv_path}")

    # Quick stats
    if csv_path.exists():
        fibrosis = 0
        normal = 0
        total = 0
        with open(csv_path) as f:
            f.readline()  # skip header
            for line in f:
                total += 1
                labels = line.split(",")[1].strip() if "," in line else ""
                if "Fibrosis" in labels:
                    fibrosis += 1
                elif labels == "No Finding":
                    normal += 1
        print(f"\nDataset stats:")
        print(f"  Total images:    {total:,}")
        print(f"  Fibrosis:        {fibrosis:,}")
        print(f"  No Finding:      {normal:,}")
        print(f"  Other pathology: {total - fibrosis - normal:,}")

    return csv_path


def download_full():
    """Download the full dataset (~42GB)."""
    check_kaggle()
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    # Check if images already exist
    images_dir = DATA_DIR / "images"
    if images_dir.exists():
        count = sum(1 for _ in images_dir.rglob("*.png"))
        if count > 1000:
            print(f"Images directory already has {count:,} files. Skipping download.")
            print(f"Delete {images_dir} and rerun to force re-download.")
            return

    print(f"Downloading full ChestX-ray14 dataset (~42GB) to: {DATA_DIR}")
    print("This will take a while depending on your internet speed...")
    print()

    cmd = [
        "kaggle", "datasets", "download",
        "-d", DATASET_SLUG,
        "-p", str(DATA_DIR),
    ]
    result = subprocess.run(cmd, text=True)
    if result.returncode != 0:
        print("Download failed. Check your Kaggle credentials and internet connection.",
              file=sys.stderr)
        sys.exit(1)

    # Extract ZIP
    for zf in sorted(DATA_DIR.glob("*.zip")):
        print(f"Extracting: {zf.name} (this takes a few minutes)...")
        subprocess.run(["unzip", "-o", "-q", str(zf), "-d", str(DATA_DIR)])
        zf.unlink()

    # Flatten: move images from images_*/images/*.png → images/*.png
    images_dir = DATA_DIR / "images"
    images_dir.mkdir(exist_ok=True)
    for subdir in sorted(DATA_DIR.glob("images_*")):
        if subdir.is_dir():
            inner = subdir / "images"
            if inner.exists():
                for png in inner.glob("*.png"):
                    png.rename(images_dir / png.name)
                inner.rmdir()
            subdir.rmdir()

    count = sum(1 for _ in images_dir.glob("*.png"))
    print(f"\nDone! {count:,} images in {images_dir}")
    print(f"\nNext step: python prepare_data.py")


def main():
    parser = argparse.ArgumentParser(
        description="Download NIH ChestX-ray14 dataset",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python download_data.py             # Full dataset (~42GB, ~112K images)
  python download_data.py --csv-only  # Just the labels CSV (~8MB, for inspection)
        """,
    )
    parser.add_argument(
        "--csv-only", action="store_true",
        help="Download only the labels CSV (quick, ~8MB)",
    )
    args = parser.parse_args()

    if args.csv_only:
        download_csv_only()
    else:
        download_full()


if __name__ == "__main__":
    main()
