
import cv2

def global_equalization(img):
    if img.ndim == 2:
        return cv2.equalizeHist(img)

    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    lab[:, :, 0] = cv2.equalizeHist(lab[:, :, 0])

    result = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    return result


def clahe_equalization(img, clip_limit=2.0, tile_grid_size=(8, 8)):
    clahe = cv2.createCLAHE(
        clipLimit=clip_limit,
        tileGridSize=tile_grid_size
    )

    if img.ndim == 2:
        return clahe.apply(img)

    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])

    result = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    return result


def equalize(img, method="global"):
    if method == "global":
        return global_equalization(img)

    elif method == "clahe":
        return clahe_equalization(img)

    else:
        raise ValueError("Method must be 'global' or 'clahe'.")
