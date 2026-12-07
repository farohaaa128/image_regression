import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def build_patch_features(img, patch=3):
    """
    Build patch-based features and target values
    from a grayscale image.
    """

    img = np.asarray(img)

    if img.ndim != 2:
        raise ValueError("Image must be grayscale")

    if patch not in (3, 5, 7):
        raise ValueError("Patch must be 3, 5, or 7")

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