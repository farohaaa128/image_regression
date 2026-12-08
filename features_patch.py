import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def _validate_image(img, patch):
    """
    Validate the input image and patch size.

    Raises ValueError when the image is empty, is not a grayscale 2D array,
    has non-positive dimensions, or is too small for the requested patch.
    """
    img = np.asarray(img)

    if img.size == 0:
        raise ValueError("Image must not be empty")

    if img.ndim != 2:
        raise ValueError("Image must be grayscale")

    if img.shape[0] < 1 or img.shape[1] < 1:
        raise ValueError(
            f"Image must have positive height and width, got shape {img.shape}"
        )

    if patch not in (3, 5, 7):
        raise ValueError("Patch must be 3, 5, or 7")

    pad = patch // 2
    if min(img.shape) <= pad:
        raise ValueError(
            f"Image shape {img.shape} is too small for patch={patch}; "
            f"height and width must both be greater than {pad}"
        )

    return img


def build_patch_features(img, patch=3):
    """
    Build patch-based features and target values
    from a grayscale image.

    Returns X with shape (H * W, patch * patch - 1) holding normalized
    neighbor values, and y with shape (H * W,) holding normalized targets.
    The center pixel is excluded from the features.
    """

    img = _validate_image(img, patch)

    # Normalize image values to [0, 1]
    img = img.astype(np.float64) / 255.0

    # Handle image boundaries
    pad = patch // 2

    padded_img = np.pad(
        img,
        pad_width=pad,
        mode="reflect"
    )

    # Extract patches around every pixel
    windows = sliding_window_view(
        padded_img,
        (patch, patch)
    )

    # Convert patches into rows
    features = windows.reshape(
        img.shape[0] * img.shape[1],
        patch * patch
    )

    # Remove the center pixel
    center = (patch * patch) // 2

    X = np.delete(features, center, axis=1)

    # Target values
    y = img.reshape(-1)

    return X, y
