import numpy as np
import pipeline


def setup_fake_model(monkeypatch):
    """Keep pipeline tests fast and independent from regression training."""

    def fake_build_features(img, mode, degree, patch):
        y = np.asarray(img).reshape(-1)
        X = np.zeros((len(y), 2))
        return X, y

    def fake_train_predict(X, y, shape, train_ratio):
        pred = np.asarray(y).reshape(shape).astype(np.uint8)
        return {
            "pred_img": pred,
            "train_mse": 0.0,
            "test_mse": 0.0,
            "fit_time": 0.01,
        }

    monkeypatch.setattr(pipeline, "build_features", fake_build_features)
    monkeypatch.setattr(pipeline, "train_predict", fake_train_predict)


def test_default_pipeline(monkeypatch):
    setup_fake_model(monkeypatch)
    img = np.full((16, 16), 120, dtype=np.uint8)

    result = pipeline.run_pipeline(img, {})

    assert result["original"].shape == (16, 16)
    assert result["noisy"] is None
    assert result["denoised"] is None
    assert result["equalized"] is None
    assert result["pred"].shape == (16, 16)
    assert result["error_map"].shape == (16, 16)
    assert set(result["metrics"]) == {"mse", "rmse", "psnr"}
    assert result["info"]["n_pixels"] == 256
    assert result["notes"] == []


def test_noise_and_denoise_pipeline(monkeypatch):
    setup_fake_model(monkeypatch)
    calls = []

    def fake_noise(img, kind, level):
        calls.append(("noise", kind, level))
        return np.clip(img.astype(int) + 10, 0, 255).astype(np.uint8)

    def fake_denoise(img, method, ksize):
        calls.append(("denoise", method, ksize))
        return np.clip(img.astype(int) - 5, 0, 255).astype(np.uint8)

    monkeypatch.setattr(pipeline, "_add_noise", fake_noise)
    monkeypatch.setattr(pipeline, "_denoise", fake_denoise)

    img = np.full((16, 16), 100, dtype=np.uint8)
    result = pipeline.run_pipeline(
        img,
        {
            "noise": "gaussian",
            "noise_level": 20,
            "denoise": "median",
            "ksize": 3,
        },
    )

    assert calls == [
        ("noise", "gaussian", 20),
        ("denoise", "median", 3),
    ]
    assert np.all(result["noisy"] == 110)
    assert np.all(result["denoised"] == 105)
    assert np.all(result["target"] == 105)


def test_equalization_pipeline(monkeypatch):
    setup_fake_model(monkeypatch)

    def fake_equalize(img, method):
        assert method == "clahe"
        return np.full_like(img, 200)

    monkeypatch.setattr(pipeline, "equalize", fake_equalize)

    img = np.full((16, 16), 100, dtype=np.uint8)
    result = pipeline.run_pipeline(
        img,
        {"equalize": True, "equalize_method": "clahe"},
    )

    assert result["equalized"] is not None
    assert np.all(result["equalized"] == 200)
    assert np.all(result["target"] == 200)


def test_patch_mode_converts_color_to_grayscale(monkeypatch):
    setup_fake_model(monkeypatch)

    img = np.zeros((16, 16, 3), dtype=np.uint8)
    result = pipeline.run_pipeline(img, {"mode": "patch"})

    assert result["original"].ndim == 2
    assert result["target"].ndim == 2
    assert any("converted to gray" in note for note in result["notes"])
