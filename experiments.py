import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from metrics import evaluate


EXPERIMENT_CONDITIONS = [
    ("Original", {"noise": "none", "denoise": "none", "equalize": False}),
    ("Noisy", {"noise": "gaussian", "noise_level": 20, "denoise": "none", "equalize": False}),
    ("Noisy + Denoising", {"noise": "gaussian", "noise_level": 20, "denoise": "median", "ksize": 3, "equalize": False}),
    ("Noisy + Denoising + Histogram Equalization", {
        "noise": "gaussian", "noise_level": 20, "denoise": "median", "ksize": 3,
        "equalize": True, "equalize_method": "global"
    }),
]

REGRESSION_MODES = [
    ("Coordinates / Linear", None, {"mode": "coords", "degree": 1}),
    ("Coordinates / Polynomial", None, {"mode": "coords", "degree": 3}),
    ("Patch 3x3", 3, {"mode": "patch", "patch": 3}),
    ("Patch 5x5", 5, {"mode": "patch", "patch": 5}),
    ("Patch 7x7", 7, {"mode": "patch", "patch": 7}),
]


def collect_results(records=None, run_fn=None, img=None):
    """Collect experiment metrics from ready records or a pipeline runner."""
    rows = []

    if records is not None:
        for item in records:
            metrics = item.get("metrics")
            if metrics is None:
                metrics = evaluate(item["reference"], item["predicted"])

            rows.append({
                "condition": item["condition"],
                "mode": item["mode"],
                "patch_size": item.get("patch_size"),
                "mse": metrics["mse"],
                "rmse": metrics["rmse"],
                "psnr": metrics["psnr"],
            })

    elif run_fn is not None and img is not None:
        for cond_name, cond_cfg in EXPERIMENT_CONDITIONS:
            for mode_name, patch_size, mode_cfg in REGRESSION_MODES:
                config = {**cond_cfg, **mode_cfg}
                try:
                    result = run_fn(img, config)
                except (NotImplementedError, ValueError):
                    continue

                if not result or result.get("pred") is None:
                    continue

                if cond_cfg["equalize"] and result.get("equalized") is not None:
                    ref_img = result["equalized"]
                elif cond_cfg["denoise"] != "none" and result.get("denoised") is not None:
                    ref_img = result["denoised"]
                elif cond_cfg["noise"] != "none" and result.get("noisy") is not None:
                    ref_img = result["noisy"]
                else:
                    ref_img = result.get("original", img)

                metrics = result.get("metrics_target") or evaluate(ref_img, result["pred"])
                rows.append({
                    "condition": cond_name,
                    "mode": mode_name,
                    "patch_size": patch_size,
                    "mse": metrics["mse"],
                    "rmse": metrics["rmse"],
                    "psnr": metrics["psnr"],
                })

    return pd.DataFrame(rows, columns=["condition", "mode", "patch_size", "mse", "rmse", "psnr"])


def save_results_csv(df, csv_path="results/results.csv"):
    """Save the experiments DataFrame to a CSV file."""
    folder = os.path.dirname(csv_path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    df.to_csv(csv_path, index=False)
    return csv_path


def plot_metric_chart(df, metric, title, ylabel, save_path):
    """Plot a grouped bar chart comparing regression modes across image conditions."""
    if df.empty or metric not in df.columns:
        return None

    plot_df = df.copy()
    plot_df[metric] = pd.to_numeric(plot_df[metric], errors="coerce")
    plot_df = plot_df.replace([np.inf, -np.inf], np.nan).dropna(subset=[metric])

    if plot_df.empty:
        return None

    pivot = plot_df.pivot(index="condition", columns="mode", values=metric)
    ax = pivot.plot(kind="bar", figsize=(10, 5))
    ax.set_title(title)
    ax.set_xlabel("Image Condition")
    ax.set_ylabel(ylabel)
    ax.legend(title="Regression Mode")
    plt.xticks(rotation=15, ha="right")
    plt.tight_layout()
    folder = os.path.dirname(save_path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    plt.savefig(save_path, dpi=150)
    plt.close()
    return save_path


def generate_charts(df, charts_dir="results/charts"):
    """Generate comparison charts for PSNR and RMSE."""
    os.makedirs(charts_dir, exist_ok=True)
    saved_paths = []

    psnr_path = plot_metric_chart(
        df,
        metric="psnr",
        title="PSNR Comparison Across Image Conditions (Higher is Better)",
        ylabel="PSNR (dB)",
        save_path=os.path.join(charts_dir, "psnr_comparison.png"),
    )
    if psnr_path:
        saved_paths.append(psnr_path)

    rmse_path = plot_metric_chart(
        df,
        metric="rmse",
        title="RMSE Comparison Across Image Conditions (Lower is Better)",
        ylabel="RMSE",
        save_path=os.path.join(charts_dir, "rmse_comparison.png"),
    )
    if rmse_path:
        saved_paths.append(rmse_path)

    return saved_paths


def run_experiments(
    records=None,
    run_fn=None,
    img=None,
    csv_path="results/results.csv",
    charts_dir="results/charts",
):
    """Run available experiments, save CSV results, and generate comparison charts."""
    df = collect_results(records=records, run_fn=run_fn, img=img)
    save_results_csv(df, csv_path=csv_path)
    generate_charts(df, charts_dir=charts_dir)
    return df