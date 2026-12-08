from pathlib import Path
import cv2
import numpy as np


TEST_IMAGES_DIR = Path(__file__).resolve().parent / "data" / "test_images"


def load_image(path, size=(128, 128)):
    """Load an image in grayscale uint8 format and resize it to (H, W)."""
    img_path = Path(path)
    if not img_path.exists():
        raise FileNotFoundError(f"Image not found: {img_path}")

    gray = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise ValueError(f"Failed to read image file: {img_path}")

    height, width = size
    resized = cv2.resize(gray, (width, height), interpolation=cv2.INTER_AREA)
    return resized.astype(np.uint8)


def load_sample(name):
    """Load a sample test image from data/test_images by name or filename."""
    candidate = TEST_IMAGES_DIR / name
    if candidate.exists() and candidate.is_file():
        return load_image(candidate)

    for ext in (".png", ".jpg", ".jpeg", ".bmp", ".webp"):
        with_ext = TEST_IMAGES_DIR / f"{name}{ext}"
        if with_ext.exists() and with_ext.is_file():
            return load_image(with_ext)

    available = [p.name for p in TEST_IMAGES_DIR.iterdir() if p.is_file()] if TEST_IMAGES_DIR.exists() else []
    raise FileNotFoundError(f"Sample '{name}' not found in {TEST_IMAGES_DIR}. Available: {available}")