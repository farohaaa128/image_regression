import numpy as np
from features_patch import build_patch_features

img = np.array([
    [10, 20, 30],
    [40, 50, 60],
    [70, 80, 90]
], dtype=np.uint8)

for size in [3, 5, 7]:

    X, y = build_patch_features(
        img,
        patch=size
    )

    print("Patch:", size)
    print("Features:", X.shape)
    print("Targets:", y.shape)
    print("----------------")