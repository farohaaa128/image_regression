from pathlib import Path
import cv2
import numpy as np

out_dir = Path("data/test_images")
out_dir.mkdir(parents=True, exist_ok=True)

H, W = 128, 128

# 1. Smooth Gradient
x = np.linspace(0, 255, W, dtype=np.float32)
y = np.linspace(0, 255, H, dtype=np.float32)
xx, yy = np.meshgrid(x, y)
gradient = ((xx + yy) / 2).astype(np.uint8)
cv2.imwrite(str(out_dir / "gradient_smooth.png"), gradient)

# 2. Checkerboard
tile = 16
checker = (
    ((np.arange(H)[:, None] // tile) + (np.arange(W)[None, :] // tile)) % 2
) * 255
cv2.imwrite(str(out_dir / "checkerboard.png"), checker.astype(np.uint8))

# 3. Geometric Shapes
shapes = np.full((H, W), 40, dtype=np.uint8)
cv2.circle(shapes, (42, 45), 25, 220, -1)
cv2.rectangle(shapes, (70, 25), (112, 68), 150, -1)
pts = np.array([[64, 75], [30, 118], [98, 118]], np.int32)
cv2.fillPoly(shapes, [pts], 255)
cv2.imwrite(str(out_dir / "geometric_shapes.png"), shapes)

# 4. Sine Wave Pattern
u = np.linspace(0, 4 * np.pi, W)
v = np.linspace(0, 4 * np.pi, H)
uu, vv = np.meshgrid(u, v)
waves = ((np.sin(uu) * np.cos(vv) + 1) * 127.5).astype(np.uint8)
cv2.imwrite(str(out_dir / "sine_waves.png"), waves)

# 5. Low-Contrast Image
low_contrast = np.clip(gradient * 0.25 + 95, 0, 255).astype(np.uint8)
cv2.circle(low_contrast, (64, 64), 30, 145, -1)
cv2.imwrite(str(out_dir / "low_contrast.png"), low_contrast)

# 6. Fine Grid & Lines
grid = np.full((H, W), 230, dtype=np.uint8)
grid[::8, :] = 30
grid[:, ::8] = 30
cv2.line(grid, (0, 0), (127, 127), 100, 2)
cv2.imwrite(str(out_dir / "textured_grid.png"), grid)

print("Saved 6 test images successfully in data/test_images/")