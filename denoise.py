import cv2
import numpy as np


def _normalize_kernel_size(ksize: int) -> int:
    k = int(ksize)
    if k < 1:
        raise ValueError("Kernel size ksize must be >= 1.")
    if k % 2 == 0:
        k += 1
    return k


def denoise_image(
    img: np.ndarray,
    method: str = "median",
    ksize: int = 3,
    sigma_color: float = 75.0,
    sigma_space: float = 75.0,
) -> np.ndarray:
    """
    Remove noise from a 2D grayscale image and return a uint8 array in [0, 255].

    Supported methods:
    - "none": return a copy of the image unchanged (as uint8)
    - "median": median filter (effective against salt-and-pepper noise)
    - "gaussian": Gaussian smoothing filter
    - "mean": box / average smoothing filter
    - "bilateral": edge-preserving bilateral filter
    """
    if img is None:
        raise ValueError("Input image cannot be None.")

    arr = np.asarray(img)
    if arr.ndim != 2:
        raise ValueError(f"Expected a 2D grayscale image (H, W), got shape {arr.shape}.")

    if not isinstance(method, str) or not method.strip():
        raise ValueError("Method must be a non-empty string.")

    method_norm = method.strip().lower()
    img_u8 = np.clip(arr, 0, 255).astype(np.uint8)

    if method_norm == "none":
        return img_u8.copy()

    k = _normalize_kernel_size(ksize)

    if method_norm == "median":
        out = cv2.medianBlur(img_u8, k)
    elif method_norm == "gaussian":
        out = cv2.GaussianBlur(img_u8, (k, k), sigmaX=0)
    elif method_norm == "mean":
        out = cv2.blur(img_u8.astype(np.float32), (k, k))
    elif method_norm == "bilateral":
        out = cv2.bilateralFilter(img_u8, d=k, sigmaColor=float(sigma_color), sigmaSpace=float(sigma_space))
    else:
        raise ValueError(
            f"Unsupported denoise method '{method}'. Expected one of: 'none', 'median', 'gaussian', 'mean', 'bilateral'."
        )

    return np.clip(out, 0, 255).astype(np.uint8)