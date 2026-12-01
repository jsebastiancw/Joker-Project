"""Utilities for downloading and locating official MediaPipe model assets."""

from __future__ import annotations

import urllib.request
from pathlib import Path

DEFAULT_MODELS_DIR = Path(__file__).resolve().parents[2] / "models" / "mediapipe"

MEDIAPIPE_MODELS: dict[str, dict[str, str]] = {
    "face_detector": {
        "filename": "blaze_face_short_range.tflite",
        "url": (
            "https://storage.googleapis.com/mediapipe-models/"
            "face_detector/blaze_face_short_range/float16/1/"
            "blaze_face_short_range.tflite"
        ),
    },
    "face_landmarker": {
        "filename": "face_landmarker.task",
        "url": (
            "https://storage.googleapis.com/mediapipe-models/"
            "face_landmarker/face_landmarker/float16/1/"
            "face_landmarker.task"
        ),
    },
}


def ensure_model(
    model_key: str,
    models_dir: str | Path = DEFAULT_MODELS_DIR,
    force_download: bool = False,
) -> Path:
    """Ensure a MediaPipe model asset exists locally, downloading it if missing.

    Args:
        model_key: Either ``"face_detector"`` or ``"face_landmarker"``.
        models_dir: Directory where model assets are stored.
        force_download: Re-download even if the file already exists.

    Returns:
        Path to the local model file.
    """
    if model_key not in MEDIAPIPE_MODELS:
        valid = ", ".join(sorted(MEDIAPIPE_MODELS))
        raise ValueError(f"Unknown model_key '{model_key}'. Valid keys: {valid}")

    spec = MEDIAPIPE_MODELS[model_key]
    target_dir = Path(models_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    target_path = target_dir / spec["filename"]

    if target_path.exists() and not force_download:
        return target_path

    tmp_path = target_path.with_suffix(target_path.suffix + ".part")
    try:
        urllib.request.urlretrieve(spec["url"], tmp_path)
        tmp_path.replace(target_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise

    return target_path


def download_all_models(
    models_dir: str | Path = DEFAULT_MODELS_DIR,
    force_download: bool = False,
) -> dict[str, Path]:
    """Download both MediaPipe face detector and face landmarker assets."""
    return {
        key: ensure_model(key, models_dir=models_dir, force_download=force_download)
        for key in MEDIAPIPE_MODELS
    }


if __name__ == "__main__":
    paths = download_all_models()
    for name, path in paths.items():
        size_kb = path.stat().st_size / 1024
        print(f"Downloaded {name}: {path} ({size_kb:.1f} KB)")
