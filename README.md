# Image Regression Using Linear Regression

## 1. Project Overview

Image Regression Using Linear Regression is a Python desktop application that treats an image as a collection of pixel values and uses regression models to reconstruct the image.

The project explores how different feature extraction techniques affect image reconstruction quality. It supports coordinate-based and patch-based regression, along with several image preprocessing techniques.

The application provides a graphical user interface (GUI) built with Tkinter, allowing users to load images, apply preprocessing operations, run regression models, visualize results, and evaluate reconstruction performance.

## 2. Project Objectives

- Load and preprocess grayscale images.
- Generate different types of image noise.
- Apply noise reduction techniques.
- Perform Global Histogram Equalization and CLAHE.
- Extract coordinate-based and patch-based features.
- Train Linear Regression models to predict pixel values.
- Reconstruct images using predicted pixel values.
- Visualize prediction errors using error maps.
- Evaluate reconstruction quality using MSE, RMSE, and PSNR.
- Compare different regression models and preprocessing configurations.

## 3. Main Features

### Image Processing

- Grayscale image loading and resizing.
- Gaussian Noise.
- Salt and Pepper Noise.
- Speckle Noise.
- Gaussian Blur.
- Median Blur.
- Bilateral Filtering.
- Global Histogram Equalization.
- CLAHE.

### Regression Models

- Coordinate-Based Regression:
  - Uses pixel coordinates (x, y) as input features.
  - Supports polynomial feature expansion.
- Patch-Based Regression:
  - Uses neighboring pixel values as input features.
  - Supports different patch sizes.
  - Excludes the center pixel from the input features.

### Evaluation

- Mean Squared Error (MSE).
- Root Mean Squared Error (RMSE).
- Peak Signal-to-Noise Ratio (PSNR).
- Error Map visualization.
- Model comparison under different image-processing conditions.

### Graphical User Interface

The Tkinter GUI allows users to:

- Load an image.
- Configure noise type and level.
- Select a denoising method.
- Apply histogram equalization.
- Choose between Coordinate and Patch Regression.
- Configure polynomial degree or patch size.
- View original, noisy, processed, and predicted images.
- View error maps and histograms.
- Review evaluation metrics.
- Compare different regression configurations.
- Save experiment results.

## 4. Project Structure

```text
image_regression/
│
├── README.md
├── requirements.txt
├── main.py
├── pipeline.py
├── gui.py
│
├── data_loader.py
├── noise.py
├── denoise.py
├── equalize.py
├── features.py
├── model.py
├── features_patch.py
├── metrics.py
├── experiments.py
│
├── data/
│   ├── test_images/
│   └── grayscale_images/
│
├── results/
│   └── run_*/
│
└── tests/
    ├── test_data_loader.py
    ├── test_noise.py
    ├── test_denoise.py
    ├── test_equalize.py
    ├── test_features.py
    ├── test_model.py
    ├── test_features_patch.py
    ├── test_metrics.py
    └── test_pipeline.py
```

## 5. Technologies and Libraries

- Python
- NumPy
- OpenCV
- Scikit-learn
- Scikit-image
- Matplotlib
- Pillow
- Pandas
- Tkinter
- Pytest

## 6. Installation and Running

### Step 1: Clone the Repository

```bash
git clone https://github.com/farohaaa128/image_regression.git
cd image_regression
```

### Step 2: Create a Virtual Environment

```bash
python -m venv .venv
```

### Step 3: Activate the Environment

Windows:

```powershell
.venv\Scripts\activate
```

macOS / Linux:

```bash
source .venv/bin/activate
```

### Step 4: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 5: Run the Application

```bash
python main.py
```

## 7. Dataset

The project uses two groups of grayscale images:

### Synthetic Test Images

Located in `data/test_images/`:

- checkerboard
- geometric_shapes
- gradient_smooth
- low_contrast
- sine_waves
- textured_grid

These images provide different visual patterns for testing image processing and regression performance.

### Additional Grayscale Images

Located in `data/grayscale_images/`:

- astronaut.png
- brick.png
- bright.png
- camera.png
- camera_bright.png
- camera_dark.png
- camera_lowcontrast.png
- checker.png
- coins.png
- dark.png
- gradient.png
- low_contrast.png
- moon.png
- pattern.png
- shapes.png
- text.png

These images provide additional examples with different brightness levels, contrast conditions, textures, edges, and image structures.

## 8. Processing Pipeline

The application follows this processing sequence:

1. Load the input image.
2. Apply noise generation (optional).
3. Apply noise reduction (optional).
4. Apply histogram equalization (optional).
5. Extract features using the selected regression mode.
6. Train the regression model.
7. Predict pixel values.
8. Reconstruct the predicted image.
9. Calculate evaluation metrics.
10. Display and save the results.

Users can choose between:

**Coordinate-Based Regression**

Uses normalized pixel coordinates and optional polynomial expansion to predict pixel values.

**Patch-Based Regression**

Uses neighboring pixels around each target pixel. The center pixel is excluded from the input features to prevent directly providing the target value to the model.

## 9. Evaluation Metrics

The project evaluates reconstructed images using:

| Metric | Description                                             |
| ------ | ------------------------------------------------------- |
| MSE    | Measures the average squared difference between images. |
| RMSE   | Measures the square root of the mean squared error.     |
| PSNR   | Measures reconstruction quality in decibels.            |

An error map is also generated to visualize the absolute difference between the reference and predicted images.

## 10. Team Organization

The project was divided into four teams, with each team responsible for a specific part of the system.

| Team   | Responsibility                                   | Main Files                                             |
| ------ | ------------------------------------------------ | ------------------------------------------------------ |
| Team 1 | Data Loading, Noise and Noise Reduction          | `data_loader.py`, `noise.py`, `denoise.py`             |
| Team 2 | Histogram Equalization and Coordinate Regression | `equalize.py`, `features.py`, `model.py`               |
| Team 3 | Patch Features, Metrics and Experiments          | `features_patch.py`, `metrics.py`, `experiments.py`    |
| Team 4 | GUI, Pipeline and Integration                    | `gui.py`, `pipeline.py`, `main.py`, `requirements.txt` |

Each team was responsible for implementing and testing its assigned modules. The final application integrates all modules into one working system.

## 11. Shared Development Conventions

The project follows these conventions:

- Images are represented as NumPy arrays.
- Images are processed in grayscale.
- The standard image representation is `uint8` with shape `(H, W)`.
- The default processing size is 128 × 128.
- Regression target values are normalized to the range [0, 1].
- Images displayed or saved use the range [0, 255] and `uint8`.
- Coordinate features are normalized before polynomial expansion.
- Images are converted to floating-point values before subtraction to avoid unsigned integer overflow.
- Patch-based features exclude the center pixel.
- Vectorized NumPy operations are preferred over pixel-by-pixel loops.
- Long-running GUI operations use background processing to keep the interface responsive.

## 12. Testing

The project includes automated tests for the main modules and pipeline integration.

To run the complete test suite:

```bash
pytest -v
```

The project test suite has successfully completed with **83 passing tests** in the latest full test run.

## 13. Results and Output

The application can save experiment outputs, including:

- Original image.
- Noisy image.
- Denoised image.
- Equalized image.
- Predicted image.
- Error map.
- Evaluation metrics.
- Experiment configuration.

Generated experiment results are stored in the `results/` directory.

## 14. Conclusion

This project demonstrates how Linear Regression can be applied to image reconstruction using different feature extraction strategies.

The comparison between coordinate-based and patch-based regression highlights the importance of local pixel information when reconstructing image details.

The integrated desktop application provides an environment for experimenting with image preprocessing techniques, regression models, and quantitative evaluation metrics.

The project can be extended in the future by exploring additional regression algorithms, more advanced image-processing techniques, and larger datasets.
