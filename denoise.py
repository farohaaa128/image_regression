import cv2
import numpy as np

SUPPORTED_METHODS = ("none", "gaussian", "median", "bilateral")


def _normalize_kernel_size(ksize: int) -> int:
    """Return an odd kernel size >= 1; even values are rounded up to the next odd number."""
    k = int(ksize)
    if k < 1:
        raise ValueError("Kernel size ksize must be >= 1.")
    if k % 2 == 0:
        k += 1
    return k


def denoise(
    img: np.ndarray,
    method: str = "median",
    ksize: int = 3,
    sigma_color: float = 75.0,
    sigma_space: float = 75.0,
) -> np.ndarray:
    """
    Remove noise from a 2D grayscale image.

    Inputs:
        img: (H, W) grayscale image.
        method: "none" | "gaussian" | "median" | "bilateral".
        ksize: filter size; even values are rounded up to the next odd number.
        sigma_color: bilateral filter color sigma (used only by "bilateral").
        sigma_space: bilateral filter space sigma (used only by "bilateral").
    Output:
        (H, W) uint8 image in [0, 255].
    """
    if img is None:
        raise ValueError("Input image cannot be None.")

    arr = np.asarray(img)
    if arr.ndim != 2:
        raise ValueError(f"Expected a 2D grayscale image (H, W), got shape {arr.shape}.")

    if not isinstance(method, str) or not method.strip():
        raise ValueError("Method must be a non-empty string.")

    method_norm = method.strip().lower()
    if method_norm not in SUPPORTED_METHODS:
        raise ValueError(
            f"Unsupported denoise method '{method}'. Expected one of: {', '.join(SUPPORTED_METHODS)}."
        )

    img_u8 = np.clip(arr, 0, 255).astype(np.uint8)

    if method_norm == "none":
        return img_u8.copy()

    k = _normalize_kernel_size(ksize)

    if method_norm == "gaussian":
        out = cv2.GaussianBlur(img_u8, (k, k), sigmaX=0)
    elif method_norm == "median":
        out = cv2.medianBlur(img_u8, k)
    else:  # bilateral
        out = cv2.bilateralFilter(
            img_u8, d=k, sigmaColor=float(sigma_color), sigmaSpace=float(sigma_space)
        )

    return np.clip(out, 0, 255).astype(np.uint8)
