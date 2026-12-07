import numpy as np

from metrics import mse, rmse, psnr, error_map, evaluate


original = np.array([
    [100, 150],
    [200, 250]
], dtype=np.uint8)

predicted = np.array([
    [110, 140],
    [190, 240]
], dtype=np.uint8)


print("MSE:", mse(original, predicted))
print("RMSE:", rmse(original, predicted))
print("PSNR:", psnr(original, predicted))

print("Error Map:")
print(error_map(original, predicted))

print("Evaluation:")
print(evaluate(original, predicted))