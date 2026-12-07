
import cv2
import numpy as np
import math
import numbers
def _validate_image(img):
    if not isinstance(img, np.ndarray):
        raise TypeError(
            f"img must be a numpy array, got {type(img).__name__}"
        )
    if img.dtype != np.uint8:
        raise TypeError(
            f"img must have dtype uint8, got {img.dtype} "
            "(convert the image to uint8 before equalization)"
        )
    if not (
        img.ndim == 2
        or (img.ndim == 3 and img.shape[2] == 3)
    ):
        raise ValueError(
            f"img must have shape (H, W) or (H, W, 3), got {img.shape}"
        )
    if img.shape[0] == 0 or img.shape[1] == 0:
        raise ValueError(f"img is empty: shape {img.shape}")

def _validate_clahe_parameters(clip_limit, tile_grid_size):
    if isinstance(clip_limit, bool) or not isinstance(
        clip_limit, numbers.Real
    ):
        raise TypeError("clip_limit must be a positive number.")
    if not math.isfinite(float(clip_limit)) or clip_limit <= 0:
        raise ValueError("clip_limit must be a finite positive number.")

    if not isinstance(tile_grid_size, (tuple, list)):
        raise TypeError(
            "tile_grid_size must be a tuple or list of two integers."
        )
    if len(tile_grid_size) != 2:
        raise ValueError(
            "tile_grid_size must contain two positive integers."
        )
    if any(
        isinstance(value, bool) or not isinstance(value, numbers.Integral)
        for value in tile_grid_size
    ):
        raise TypeError(
            "tile_grid_size must contain two positive integers."
        )

    if any(value <= 0 for value in tile_grid_size):
        raise ValueError(
            "tile_grid_size must contain two positive integers."
        )
    
def global_equalization(img):
    _validate_image(img)
    if img.ndim == 2:
        return cv2.equalizeHist(img)

    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    lab[:, :, 0] = cv2.equalizeHist(lab[:, :, 0])

    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

def clahe_equalization(img, clip_limit=2.0, tile_grid_size=(8, 8)):
    _validate_image(img)
    _validate_clahe_parameters(clip_limit, tile_grid_size)

    clahe = cv2.createCLAHE(
        clipLimit=float(clip_limit),
        tileGridSize=tuple(int(value) for value in tile_grid_size)
    )
    if img.ndim == 2:
        return clahe.apply(img)

    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])

    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

def equalize(img, method="global"):
    if method == "global":
        return global_equalization(img)

    if method == "clahe":
        return clahe_equalization(img)

    raise ValueError("Method must be 'global' or 'clahe'.")
