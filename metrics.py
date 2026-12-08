import numpy as np


IMAGE_MIN = 0.0
IMAGE_MAX = 255.0


def _validate_images(a, b):
    """Validate two grayscale images and return them as float arrays."""
    a = np.asarray(a)
    b = np.asarray(b)

    if a.size == 0 or b.size == 0:
        raise ValueError("Images must not be empty")

    if a.ndim != 2 or b.ndim != 2:
        raise ValueError("Images must be grayscale 2D arrays")

    if a.shape != b.shape:
        raise ValueError("Images must have the same shape")

    return a.astype(np.float64), b.astype(np.float64)


def _validate_image_range(*images):
    """Validate that image values stay inside the documented [0, 255] range."""
    for img in images:
        if img.min() < IMAGE_MIN or img.max() > IMAGE_MAX:
            raise ValueError(
                "PSNR expects images in the range [0, 255], "
                f"got values from {img.min()} to {img.max()}"
            )


def mse(a, b):
    """Calculate Mean Squared Error between two grayscale images."""
    a, b = _validate_images(a, b)
    return float(np.mean((a - b) ** 2))


def rmse(a, b):
    """Calculate Root Mean Squared Error between two grayscale images."""
    return float(np.sqrt(mse(a, b)))


def psnr(a, b):
    """Calculate PSNR for grayscale images with values in the range [0, 255].

    Raises ValueError when either image is empty, the shapes differ, the
    arrays are not grayscale, or the values fall outside [0, 255].
    """
    a, b = _validate_images(a, b)
    _validate_image_range(a, b)

    error = mse(a, b)

    if error == 0:
        return float("inf")

    max_value = IMAGE_MAX
    return float(10 * np.log10((max_value ** 2) / error))


def error_map(a, b):
    """Create a uint8 image showing absolute pixel differences."""
    a, b = _validate_images(a, b)
    difference = np.abs(a - b)

    return np.clip(difference, 0, 255).astype(np.uint8)


def evaluate(original, predicted):
    """Calculate all image quality metrics (MSE, RMSE, PSNR)."""
    return {
        "mse": mse(original, predicted),
        "rmse": rmse(original, predicted),
        "psnr": psnr(original, predicted)
    }
