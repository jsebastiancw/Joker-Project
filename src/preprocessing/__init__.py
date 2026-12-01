"""OpenCV and MediaPipe preprocessing modules for the Joker Project."""

from .face_processor import (
    BoundingBox,
    FaceCropResult,
    FaceDetectorProcessor,
    FaceLandmarkResult,
    FaceLandmarkerProcessor,
    compute_geometric_features,
    compute_temporal_landmark_features,
    draw_debug_overlay,
)
from .frame_extractor import (
    MediaLoadError,
    VideoFrame,
    extract_video_frames,
    load_image_rgb,
)
from .model_downloader import (
    DEFAULT_MODELS_DIR,
    MEDIAPIPE_MODELS,
    download_all_models,
    ensure_model,
)
from .pipeline import (
    ImagePreprocessingOutput,
    MediaPipePreprocessor,
    VideoPreprocessingOutput,
    normalize_for_efficientnet,
)

__all__ = [
    "BoundingBox",
    "DEFAULT_MODELS_DIR",
    "FaceCropResult",
    "FaceDetectorProcessor",
    "FaceLandmarkResult",
    "FaceLandmarkerProcessor",
    "ImagePreprocessingOutput",
    "MEDIAPIPE_MODELS",
    "MediaLoadError",
    "MediaPipePreprocessor",
    "VideoFrame",
    "VideoPreprocessingOutput",
    "compute_geometric_features",
    "compute_temporal_landmark_features",
    "download_all_models",
    "draw_debug_overlay",
    "ensure_model",
    "extract_video_frames",
    "load_image_rgb",
    "normalize_for_efficientnet",
]
