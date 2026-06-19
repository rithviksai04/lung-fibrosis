"""Image/DICOM preprocessing service for the API."""

from __future__ import annotations

import numpy as np
from PIL import Image, UnidentifiedImageError
from scipy import ndimage
from skimage import measure, morphology

from ..config import IMAGE_SIZE

try:
    import pydicom
except ImportError:
    pydicom = None

LUNG_WINDOW = (-1350, 150)


def load_dicom_to_array(file_bytes: bytes) -> np.ndarray:
    """Load DICOM from bytes and convert to HU."""
    if pydicom is None:
        raise ImportError("pydicom required for DICOM files")

    from io import BytesIO

    ds = pydicom.dcmread(BytesIO(file_bytes), force=False)
    pixel_array = ds.pixel_array.astype(np.float64)
    if pixel_array.ndim == 3:
        pixel_array = pixel_array[0]
    slope = float(getattr(ds, "RescaleSlope", 1))
    intercept = float(getattr(ds, "RescaleIntercept", 0))
    return pixel_array * slope + intercept


def apply_lung_window(image: np.ndarray) -> np.ndarray:
    lo, hi = LUNG_WINDOW
    image = np.clip(image, lo, hi)
    return ((image - lo) / (hi - lo)).astype(np.float32)


def segment_lungs(image: np.ndarray) -> np.ndarray:
    binary = image < -300
    binary = morphology.remove_small_objects(binary, min_size=500)
    cleared = morphology.remove_small_holes(binary, area_threshold=2000)
    labels = measure.label(cleared)
    regions = sorted(measure.regionprops(labels), key=lambda r: r.area, reverse=True)

    if len(regions) < 2:
        return np.ones_like(image, dtype=bool)

    mask = np.zeros_like(image, dtype=bool)
    for region in regions[:2]:
        mask[labels == region.label] = True
    return ndimage.binary_fill_holes(mask)


def preprocess_dicom_bytes(file_bytes: bytes) -> np.ndarray:
    """DICOM bytes → (224, 224) float32 array normalized to [0, 1]."""
    hu = load_dicom_to_array(file_bytes)
    mask = segment_lungs(hu)
    hu = hu * mask
    windowed = apply_lung_window(hu)
    img = Image.fromarray((windowed * 255).astype(np.uint8))
    img = img.resize((IMAGE_SIZE, IMAGE_SIZE), Image.LANCZOS)
    return np.array(img, dtype=np.float32) / 255.0


def preprocess_image_bytes(file_bytes: bytes) -> np.ndarray:
    """PNG/JPG bytes → (224, 224) float32 array normalized to [0, 1]."""
    from io import BytesIO

    try:
        img = Image.open(BytesIO(file_bytes))
        img.load()
    except UnidentifiedImageError as exc:
        raise ValueError("Uploaded bytes are not a valid PNG/JPEG image") from exc

    img = img.convert("L")
    img = img.resize((IMAGE_SIZE, IMAGE_SIZE), Image.LANCZOS)
    return np.array(img, dtype=np.float32) / 255.0


def preprocess_upload(file_bytes: bytes, filename: str) -> np.ndarray:
    """Auto-detect file type and preprocess."""
    if filename.lower().endswith(".dcm"):
        return preprocess_dicom_bytes(file_bytes)
    return preprocess_image_bytes(file_bytes)
