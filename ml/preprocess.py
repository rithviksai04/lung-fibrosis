"""
DICOM / image preprocessing pipeline for lung fibrosis detection.

Pipeline:
  1. Load DICOM → pixel array
  2. Convert to Hounsfield Units (HU)
  3. Apply lung window: clip [-1350, 150]
  4. Lung segmentation (threshold + connected components)
  5. Resize to 224x224
  6. Normalize to [0, 1]
"""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage
from skimage import measure, morphology
from tqdm import tqdm

try:
    import pydicom
except ImportError:
    pydicom = None

IMG_SIZE = 224
LUNG_WINDOW = (-1350, 150)  # W:1500 / L:-600


def load_dicom(path: str) -> np.ndarray:
    """Load a DICOM file and convert to Hounsfield Units."""
    if pydicom is None:
        raise ImportError("pydicom is required for DICOM files: pip install pydicom")

    ds = pydicom.dcmread(path)
    pixel_array = ds.pixel_array.astype(np.float64)

    slope = float(getattr(ds, "RescaleSlope", 1))
    intercept = float(getattr(ds, "RescaleIntercept", 0))
    hu_image = pixel_array * slope + intercept

    return hu_image


def apply_lung_window(image: np.ndarray) -> np.ndarray:
    """Clip HU values to lung window range and normalize to [0, 1]."""
    lo, hi = LUNG_WINDOW
    image = np.clip(image, lo, hi)
    image = (image - lo) / (hi - lo)
    return image.astype(np.float32)


def segment_lungs(image: np.ndarray, hu_threshold: float = -300) -> np.ndarray:
    """
    Simple lung segmentation via thresholding + connected components.
    Returns a binary mask of lung regions.
    """
    binary = image < hu_threshold
    binary = morphology.remove_small_objects(binary, min_size=500)

    cleared = morphology.remove_small_holes(binary, area_threshold=2000)
    labels = measure.label(cleared)

    regions = measure.regionprops(labels)
    if len(regions) < 2:
        return np.ones_like(image, dtype=bool)

    regions = sorted(regions, key=lambda r: r.area, reverse=True)
    lung_mask = np.zeros_like(image, dtype=bool)
    for region in regions[:2]:
        lung_mask[labels == region.label] = True

    lung_mask = ndimage.binary_fill_holes(lung_mask)
    return lung_mask


def preprocess_dicom(path: str, apply_segmentation: bool = True) -> np.ndarray:
    """Full DICOM preprocessing pipeline → (224, 224) float32 array."""
    hu_image = load_dicom(path)

    if apply_segmentation:
        mask = segment_lungs(hu_image)
        hu_image = hu_image * mask

    windowed = apply_lung_window(hu_image)

    img = Image.fromarray((windowed * 255).astype(np.uint8))
    img = img.resize((IMG_SIZE, IMG_SIZE), Image.LANCZOS)

    return np.array(img, dtype=np.float32) / 255.0


def preprocess_image(path: str) -> np.ndarray:
    """Preprocess a regular image (PNG/JPG) → (224, 224) float32 array."""
    img = Image.open(path).convert("L")
    img = img.resize((IMG_SIZE, IMG_SIZE), Image.LANCZOS)
    return np.array(img, dtype=np.float32) / 255.0


def preprocess_file(path: str) -> np.ndarray:
    """Auto-detect file type and preprocess accordingly."""
    path_lower = str(path).lower()
    if path_lower.endswith(".dcm"):
        return preprocess_dicom(path)
    else:
        return preprocess_image(path)


def batch_preprocess(input_dir: str, output_dir: str) -> None:
    """Preprocess all DICOM/image files in a directory and save as .npy."""
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    extensions = {".dcm", ".png", ".jpg", ".jpeg"}
    files = [f for f in input_path.rglob("*") if f.suffix.lower() in extensions]

    print(f"Found {len(files)} files to preprocess")

    for filepath in tqdm(files, desc="Preprocessing"):
        try:
            arr = preprocess_file(str(filepath))
            save_name = filepath.stem + ".npy"
            np.save(output_path / save_name, arr)
        except Exception as e:
            print(f"Failed: {filepath.name} — {e}")


def main():
    parser = argparse.ArgumentParser(description="Preprocess DICOM/image files")
    parser.add_argument("input_dir", help="Input directory with DICOM/image files")
    parser.add_argument("output_dir", help="Output directory for .npy arrays")
    parser.add_argument(
        "--no-segment", action="store_true", help="Skip lung segmentation"
    )
    args = parser.parse_args()
    batch_preprocess(args.input_dir, args.output_dir)


if __name__ == "__main__":
    main()
