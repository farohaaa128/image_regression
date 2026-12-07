import numpy as np


def _validate_images(a, b):
    """Validate two grayscale images."""
    a = np.asarray(a)
    b = np.asarray(b)

    if a.ndim != 2 or b.ndim != 2:
        raise ValueError("Images must be grayscale 2D arrays")

    if a.shape != b.shape:
        raise ValueError("Images must have the same shape")

    return a.astype(np.float64), b.astype(np.float64)


def mse(a, b):
    """Calculate Mean Squared Error between two images."""
    a, b = _validate_images(a, b)
    return float(np.mean((a - b) ** 2))


def rmse(a, b):
    """Calculate Root Mean Squared Error."""
    return float(np.sqrt(mse(a, b)))


def psnr(a, b):
    """Calculate PSNR for images in range [0, 255]."""
    error = mse(a, b)

    if error == 0:
        return float("inf")

    max_value = 255.0
    return float(10 * np.log10((max_value ** 2) / error))


def error_map(a, b):
    """Create a uint8 image showing absolute pixel differences."""
    a, b = _validate_images(a, b)
    difference = np.abs(a - b)

    return np.clip(difference, 0, 255).astype(np.uint8)


def evaluate(original, predicted):
    """Calculate all image quality metrics."""
    return {
        "mse": mse(original, predicted),
        "rmse": rmse(original, predicted),
        "psnr": psnr(original, predicted)
    }