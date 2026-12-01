Image Regression Using Linear Regression
Project Overview
Objective: Treat an image as a set of pixel data, train regression models to predict pixel values, reconstruct the image, and evaluate the result.
Main techniques:
Image loading and preprocessing
Noise generation and noise reduction
Histogram Equalization
Coordinate-based and Patch-based feature extraction
Linear Regression
Image reconstruction and error analysis
Evaluation: MSE, RMSE, and PSNR.
The project is a Python desktop application with a Tkinter GUI.
1. Team Organization
The project is divided into 4 teams (2 members per team). Each team has clear ownership of its files.
Team	Area	Files
Team 1	Data Loading, Noise & Noise Reduction	data_loader.py, noise.py, denoise.py
Team 2	Histogram Equalization & Coordinate Regression	equalize.py, features.py, model.py
Team 3	Patch Features, Metrics & Experiments	features_patch.py, metrics.py, experiments.py
Team 4	GUI, Pipeline & Integration	gui.py, pipeline.py, main.py, requirements.txt
Individual responsibilities inside each team
Team 1 – Data Loading, Noise & Noise Reduction
Member 1: data_loader.py and noise.py
Member 2: denoise.py and denoising comparison experiments
Team 2 – Histogram Equalization & Coordinate Regression
Member 1: equalize.py
Member 2: Coordinate-based features.py and model.py
Team 3 – Patch Features, Metrics & Experiments
Member 1: features_patch.py
Member 2: metrics.py and experiments.py
Team 4 – GUI, Pipeline & Integration
Member 1: gui.py
Member 2: pipeline.py, main.py, project integration and GitHub coordination
Each team should review and test the other member's work before delivery.
2. Project Structure
image_regression/
├── README.md
├── requirements.txt
├── main.py
├── pipeline.py
├── gui.py
├── data_loader.py
├── noise.py
├── denoise.py
├── equalize.py
├── features.py
├── model.py
├── features_patch.py
├── metrics.py
├── experiments.py
├── data/
│   └── test_images/
├── results/
│   ├── images/
│   ├── charts/
│   └── results.csv
├── docs/
│   ├── report/
│   └── presentation/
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
3. Installation and Running
Create and activate a virtual environment
python -m venv venv
Windows:
venv\Scripts\activate
macOS / Linux:
source venv/bin/activate
Install dependencies
pip install -r requirements.txt
Run the application
python main.py
Suggested requirements.txt
numpy
opencv-python
scikit-learn
scikit-image
matplotlib
Pillow
pandas
Tkinter is included with most Python installations. On some Linux distributions, it may need to be installed separately.
4. Shared Development Rules
All teams must follow these conventions to avoid integration problems:
Images are NumPy arrays with dtype=uint8, grayscale, and shape (H, W).
The default image size is 128 x 128.
Regression target values should be normalized to the range [0, 1].
Images returned for display or saving should be in the range [0, 255] and use uint8.
Normalize coordinate features to [0, 1] before polynomial expansion.
Convert images to float before subtracting them to avoid uint8 overflow.
Use NumPy vectorization instead of loops over individual pixels whenever possible.
Every public function should have a short docstring explaining its inputs and outputs.
Each team must test its own module before handing it over.
Do not change agreed function names, parameters, or return formats without informing the other teams.
5. Processing Pipeline
The intended processing flow is:
Load Image
    |
    v
Add Noise (optional)
    |
    v
Noise Reduction (optional)
    |
    v
Histogram Equalization (optional)
    |
    v
Feature Extraction
    |--------------------------|
    v                          v
Coordinate Features       Patch Features
    |                          |
    v                          v
Linear Regression Model   Linear Regression Model
    |                          |
    |--------------------------|
               |
               v
       Reconstruct Image
               |
               v
       Evaluate Results
       MSE / RMSE / PSNR
               |
               v
       Display and Save
The user should be able to choose between:
Coordinates-Based Regression: features are generated from each pixel's (x, y) coordinates, with optional polynomial expansion.
Patch-Based Regression: features are generated from neighboring pixels around each target pixel. The center pixel must be excluded from the input features.
6. Module Responsibilities and Function Contracts
The following function names and return formats are the shared contract between teams. Agree on any changes before implementation.
File	Suggested function	Expected output
data_loader.py	load_image(path, size=(128, 128))	Grayscale uint8 image
data_loader.py	load_sample(name)	Grayscale uint8 image
noise.py	add_noise(img, kind, level)	Noisy uint8 image
denoise.py	denoise(img, method, ksize=3)	Denoised uint8 image
equalize.py	equalize(img, method="global")	Equalized uint8 image
equalize.py	get_histogram(img)	Histogram data
equalize.py	plot_histogram(img)	Matplotlib Figure
features.py	build_coord_features(shape, degree=1)	Coordinate feature matrix
model.py	train_predict(X, y, shape, train_ratio=0.8)	Prediction result dictionary
features_patch.py	build_patch_features(img, patch=3)	Patch feature matrix and target values
metrics.py	mse(a, b)	Float
metrics.py	rmse(a, b)	Float
metrics.py	psnr(a, b)	Float
metrics.py	error_map(a, b)	uint8 error image
metrics.py	evaluate(original, predicted)	Dictionary of metrics
experiments.py	run_experiments(...)	Results table / DataFrame and saved charts
pipeline.py	run_pipeline(img, config)	Results dictionary
pipeline.py	save_results(results, folder)	Saved output files
Important interface notes
build_coord_features() and build_patch_features() must use a consistent target format.
The model should return a prediction for the full image, reshaped to (H, W).
A suggested model result is:
{
    "pred_img": predicted_image,
    "fit_time": fit_time,
    "train_mask": train_mask
}
A suggested pipeline result is:
{
    "original": original_image,
    "noisy": noisy_image,
    "denoised": denoised_image,
    "equalized": equalized_image,
    "pred": predicted_image,
    "error_map": error_image,
    "metrics": {
        "mse": mse_value,
        "rmse": rmse_value,
        "psnr": psnr_value
    },
    "fit_time": fit_time
}
Optional processing steps should be represented clearly in config, for example:
config = {
    "noise": "gaussian",       # none | gaussian | salt_pepper | speckle
    "noise_level": 20,
    "denoise": "median",       # none | gaussian | median | bilateral
    "ksize": 3,
    "equalize": True,
    "equalize_method": "global",  # global | clahe
    "mode": "coords",          # coords | patch
    "degree": 3,               # used in coords mode
    "patch": 3                 # used in patch mode
}
7. Detailed Team Tasks
Team 1 – Data Loading, Noise & Noise Reduction
Files: data_loader.py, noise.py, denoise.py
Member 1 – Data Loading and Noise
Implement load_image() to read an image in grayscale and resize it.
Implement load_sample() for sample images if available.
Prepare at least 5 test images in data/test_images/.
Implement Gaussian Noise, Salt & Pepper Noise, and Speckle Noise.
Implement a unified add_noise() function.
Ensure the output is clipped to [0, 255] and converted to uint8.
Member 2 – Noise Reduction
Implement Gaussian Blur.
Implement Median Blur.
Implement Bilateral Filter.
Test the filters on the different noise types.
Compare their results using PSNR.
Prepare before-and-after comparison images and a small results table.
Team deliverables: Three working modules, tests, sample images, and a denoising comparison.
Team 2 – Histogram Equalization & Coordinate Regression
Files: equalize.py, features.py, model.py
Member 1 – Histogram Equalization
Implement Global Histogram Equalization using OpenCV.
Implement CLAHE as an additional method.
Extract histogram values.
Plot histograms before and after equalization.
Study how equalization affects the regression results.
Member 2 – Coordinate Features and Model
Generate pixel coordinate features using meshgrid.
Normalize coordinates to [0, 1].
Apply PolynomialFeatures with suitable degrees.
Train a LinearRegression model.
Predict pixel values and reconstruct the image.
Split pixels into training and testing sets and report the errors separately.
Measure training time.
Compare with Ridge Regression if time allows.
Team deliverables: Working equalization, coordinate feature extraction, regression model, tests, and sample outputs.
Team 3 – Patch Features, Metrics & Experiments
Files: features_patch.py, metrics.py, experiments.py
Member 1 – Patch-Based Features
Generate a neighborhood patch for each pixel.
Test patch sizes 3, 5, and 7.
Use np.pad(mode="reflect") to handle image borders.
Use sliding_window_view where suitable.
Exclude the center pixel from the input features to avoid directly giving the model the answer.
Return features and target values in the agreed format.
Member 2 – Evaluation and Experiments
Implement MSE, RMSE, and PSNR.
Implement an Error Map using the absolute difference between images.
Implement an evaluate() function that returns all metrics.
Run experiments for the available image-processing cases and regression modes.
Save results in CSV format.
Generate charts comparing the results.
Team deliverables: Patch feature module, metrics and experiments modules, tests, comparison tables, and charts.
Team 4 – GUI, Pipeline & Integration
Files: gui.py, pipeline.py, main.py, requirements.txt
Member 1 – GUI
Build the desktop interface using Tkinter and ttk.
Add a Load Image button.
Add controls for noise type and noise level.
Add controls for denoising and histogram equalization.
Add a choice between Coordinates-Based and Patch-Based regression.
Add controls for polynomial degree and patch size.
Add Run and Save Results buttons.
Display original, noisy, processed, and predicted images.
Display the Error Map, histograms, and evaluation metrics.
Use a background thread for long-running processing so the GUI does not freeze.
Member 2 – Pipeline and Project Integration
Create the project skeleton and shared function stubs at the beginning.
Implement run_pipeline() to call the modules in the correct order.
Implement save_results() to save images, charts, and CSV results.
Connect the GUI to the pipeline.
Manage branches and pull requests.
Run integration tests and resolve integration errors.
Maintain main.py, requirements.txt, and this README.
Team deliverables: A working GUI connected to the processing pipeline and a runnable integrated application.
8. Work Schedule and Handoffs
The target is to finish the individual team modules by Wednesday, 2 December, then use Thursday, 3 December for final integration and testing.
Date	Team 1	Team 2	Team 3	Team 4
Sat 28/11	Start loading, noise and denoising	Start equalization and coordinate regression using sample images	Start patch features and metrics using sample images	Create repository, project skeleton, interfaces/stubs, and initial GUI
Sun 29/11	Complete core preprocessing modules	Continue equalization, features and model	Continue patch features, metrics and experiments	Build GUI using stubs and test the interface
Mon 30/11	Test and hand over modules	Complete and test core modules	Continue experiments using agreed sample data and temporary model outputs	Continue pipeline and prepare integration points
Tue 1/12	Fix issues found during handoff	Finalize model outputs and hand over	Finalize patch features, metrics and experiment outputs	Connect available modules and test partial pipeline
Wed 2/12	Support fixes if needed	Support fixes if needed	Deliver final tables and charts	Receive all final modules and prepare the complete integration
Thu 3/12	Help test preprocessing	Help test regression	Verify evaluation and experiment results	Lead final integration, full testing and application fixes
Handoff rules
Teams should not wait to start: use the sample images and agreed stubs while upstream modules are being developed.
Team 4 should create the repository skeleton and function stubs on Saturday.
Team 1 should hand over its tested preprocessing modules as early as possible, with the core handoff targeted for Monday.
Team 2 should provide a working coordinate-regression version by Tuesday.
Team 3 should use temporary/sample outputs until the real model is available, then run the final comparisons.
Wednesday is the final code handoff day. Thursday is reserved for integration, bug fixing, and full-system testing.
9. Git Workflow
Use one branch per team:
git checkout -b team1/data-noise
git add .
git commit -m "team1: implement data loading and noise"
git push origin team1/data-noise
Suggested branch names:
team1/data-noise
team2/histogram-coordinate-regression
team3/patch-evaluation
team4/gui-integration
Rules:
Do not push directly to main.
Open a Pull Request when a module is ready.
Ask another team to review the Pull Request.
Pull the latest main before starting work each day.
Commit small changes with clear messages.
Do not edit another team's files without coordinating with its owners.
10. Experiments and Results
Run the selected images through the available combinations and record MSE, RMSE, and PSNR.
Image condition	Coordinates / Linear	Coordinates / Polynomial	Patch 3×3	Patch 5×5	Patch 7×7
Original					
Noisy					
Noisy + Denoising					
Noisy + Denoising + Histogram Equalization					
For the report, include:
Original, predicted, and error-map images side by side.
A comparison of training error and held-out pixel error.
The effect of noise level.
A comparison of denoising methods.
The effect of histogram equalization.
A comparison between coordinate-based and patch-based features.
11. Definition of Done
A team is ready to hand over its work when:
Its assigned files are implemented.
Its functions follow the agreed API.
Its tests pass.
It has tested its code on sample images.
It has documented its public functions.
It has provided a short example of inputs and outputs.
It has committed and pushed its work to its team branch.
It has informed Team 4 that the files are ready for integration.
12. Common Pitfalls
Subtracting uint8 images directly can cause overflow. Convert to float first.
Coordinate features should be normalized before polynomial expansion.
Including the center pixel in patch features can produce misleadingly low error.
Simple linear regression on only (x, y) coordinates may produce a smooth approximation rather than detailed reconstruction.
Training inside the GUI main thread can freeze the interface. Use a worker thread.
Keep a reference to ImageTk.PhotoImage; otherwise, displayed images may disappear.
Large images can slow down training. Start with 128 × 128.
13. Report and Presentation Outline
Introduction and project objective
Dataset and noise models – Team 1
Noise reduction comparison – Team 1
Histogram Equalization – Team 2
Feature extraction and regression model – Teams 2 and 3
Results and error analysis – Team 3
GUI and system architecture – Team 4
Conclusion and possible improvements – All teams
