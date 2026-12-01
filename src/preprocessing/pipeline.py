"""End-to-end OpenCV + MediaPipe preprocessing pipeline for images and videos."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .face_processor import (
    FaceCropResult,
    FaceDetectorProcessor,
    FaceLandmarkResult,
    FaceLandmarkerProcessor,
    SelectionStrategy,
    compute_temporal_landmark_features,
)
from .frame_extractor import extract_video_frames, load_image_rgb
from .model_downloader import DEFAULT_MODELS_DIR

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def normalize_for_efficientnet(faces_rgb: np.ndarray) -> np.ndarray:
    """Convert ``uint8`` RGB face crop(s) to ImageNet-normalized NCHW float32.

    Accepts either a single crop ``(H, W, 3)`` or a sequence ``(T, H, W, 3)``.
    Returns ``(3, H, W)`` or ``(T, 3, H, W)`` float32 array ready for
    ``torch.from_numpy(...)`` and EfficientNet-B4.
    """
    arr = faces_rgb.astype(np.float32) / 255.0
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    if arr.ndim == 3:
        return np.transpose(arr, (2, 0, 1))
    if arr.ndim == 4:
        return np.transpose(arr, (0, 3, 1, 2))
    raise ValueError(f"Expected 3D or 4D RGB array, got shape {faces_rgb.shape}")


@dataclass
class ImagePreprocessingOutput:
    """Structured MediaPipe output for a single facial image."""

    face_found: bool
    face_rgb: np.ndarray | None
    landmark_features: np.ndarray | None
    raw_result: FaceCropResult | FaceLandmarkResult | None

    def to_efficientnet_array(self) -> np.ndarray | None:
        if self.face_rgb is None:
            return None
        return normalize_for_efficientnet(self.face_rgb)


@dataclass
class VideoPreprocessingOutput:
    """Structured MediaPipe output for a video sequence."""

    faces_rgb: np.ndarray  # Shape: (T, H, W, 3), uint8 (T may be 0 if no faces found)
    landmark_features: np.ndarray | None  # Shape: (T, F), float32 if landmarks enabled
    frame_indices: list[int]
    timestamps_ms: list[int]
    total_frames_sampled: int
    raw_results: list[FaceCropResult | FaceLandmarkResult]

    @property
    def num_faces_detected(self) -> int:
        return len(self.frame_indices)

    def to_efficientnet_array(self) -> np.ndarray:
        """Return ``(T, 3, H, W)`` ImageNet-normalized float32 sequence."""
        if self.num_faces_detected == 0:
            return np.empty((0, 3, 0, 0), dtype=np.float32)
        return normalize_for_efficientnet(self.faces_rgb)


class MediaPipePreprocessor:
    """Unified OpenCV + MediaPipe preprocessor for the Joker Project.

    Args:
        use_landmarks: If ``False`` (default, Stage 1 MVP), uses MediaPipe Face
            Detector for fast face cropping. If ``True`` (Stage 2), uses
            MediaPipe Face Landmarker to produce both the face crop and
            geometric/temporal landmark features in a single pass.
        output_face_blendshapes: Include 52 facial blendshape scores when
            ``use_landmarks=True``.
        margin: Fractional padding added around each face bounding box
            (default ``0.25`` = 25% per side).
        target_size: Output crop ``(width, height)`` for EfficientNet-B4
            (default ``(380, 380)``).
        min_detection_confidence: Minimum MediaPipe face detection confidence.
        selection_strategy: How to choose the primary face when multiple faces
            appear (``"largest"`` or ``"highest_confidence"``).
        models_dir: Directory containing downloaded MediaPipe ``.tflite`` /
            ``.task`` assets.
    """

    def __init__(
        self,
        *,
        use_landmarks: bool = False,
        output_face_blendshapes: bool = True,
        margin: float = 0.25,
        target_size: tuple[int, int] = (380, 380),
        min_detection_confidence: float = 0.5,
        selection_strategy: SelectionStrategy = "largest",
        models_dir: str | Path = DEFAULT_MODELS_DIR,
    ) -> None:
        self.use_landmarks = use_landmarks
        self.output_face_blendshapes = output_face_blendshapes
        self.margin = margin
        self.target_size = target_size
        self.min_detection_confidence = min_detection_confidence
        self.selection_strategy = selection_strategy
        self.models_dir = Path(models_dir)

    def process_image(self, image_path: str | Path) -> ImagePreprocessingOutput:
        """Load an image, detect/crop the primary face, and extract features."""
        rgb = load_image_rgb(image_path)
        return self.process_rgb_image(rgb)

    def process_rgb_image(self, image_rgb: np.ndarray) -> ImagePreprocessingOutput:
        """Process an already-loaded RGB image array."""
        if self.use_landmarks:
            with FaceLandmarkerProcessor(
                models_dir=self.models_dir,
                running_mode="image",
                min_face_detection_confidence=self.min_detection_confidence,
                output_face_blendshapes=self.output_face_blendshapes,
                margin=self.margin,
                target_size=self.target_size,
            ) as landmarker:
                result = landmarker.process_frame(image_rgb)
                if result is None:
                    return ImagePreprocessingOutput(
                        face_found=False,
                        face_rgb=None,
                        landmark_features=None,
                        raw_result=None,
                    )
                return ImagePreprocessingOutput(
                    face_found=True,
                    face_rgb=result.face_rgb,
                    landmark_features=result.combined_feature_vector(),
                    raw_result=result,
                )

        with FaceDetectorProcessor(
            models_dir=self.models_dir,
            running_mode="image",
            min_detection_confidence=self.min_detection_confidence,
            margin=self.margin,
            target_size=self.target_size,
            selection_strategy=self.selection_strategy,
        ) as detector:
            result = detector.detect_and_crop(image_rgb)
            if result is None:
                return ImagePreprocessingOutput(
                    face_found=False,
                    face_rgb=None,
                    landmark_features=None,
                    raw_result=None,
                )
            return ImagePreprocessingOutput(
                face_found=True,
                face_rgb=result.face_rgb,
                landmark_features=None,
                raw_result=result,
            )

    def process_video(
        self,
        video_path: str | Path,
        *,
        sample_fps: float | None = 2.0,
        max_frames: int | None = 32,
        uniform_sample: bool = False,
    ) -> VideoPreprocessingOutput:
        """Extract frames with OpenCV and run MediaPipe in ``VIDEO`` mode."""
        faces: list[np.ndarray] = []
        frame_indices: list[int] = []
        timestamps_ms: list[int] = []
        raw_results: list[FaceCropResult | FaceLandmarkResult] = []
        total_sampled = 0

        frames = extract_video_frames(
            video_path,
            sample_fps=sample_fps,
            max_frames=max_frames,
            uniform_sample=uniform_sample,
        )

        if self.use_landmarks:
            landmark_results: list[FaceLandmarkResult] = []
            with FaceLandmarkerProcessor(
                models_dir=self.models_dir,
                running_mode="video",
                min_face_detection_confidence=self.min_detection_confidence,
                output_face_blendshapes=self.output_face_blendshapes,
                margin=self.margin,
                target_size=self.target_size,
            ) as landmarker:
                for vf in frames:
                    total_sampled += 1
                    res = landmarker.process_frame(
                        vf.image_rgb,
                        frame_index=vf.index,
                        timestamp_ms=vf.timestamp_ms,
                    )
                    if res is not None:
                        faces.append(res.face_rgb)
                        frame_indices.append(vf.index)
                        timestamps_ms.append(vf.timestamp_ms)
                        landmark_results.append(res)
                        raw_results.append(res)

            if landmark_results:
                static_feats = np.stack(
                    [r.combined_feature_vector() for r in landmark_results], axis=0
                )
                temporal_feats = compute_temporal_landmark_features(landmark_results)
                landmark_features: np.ndarray | None = np.concatenate(
                    [static_feats, temporal_feats], axis=1
                )
            else:
                landmark_features = np.empty((0, 0), dtype=np.float32)
        else:
            with FaceDetectorProcessor(
                models_dir=self.models_dir,
                running_mode="video",
                min_detection_confidence=self.min_detection_confidence,
                margin=self.margin,
                target_size=self.target_size,
                selection_strategy=self.selection_strategy,
            ) as detector:
                for vf in frames:
                    total_sampled += 1
                    res = detector.detect_and_crop(
                        vf.image_rgb,
                        frame_index=vf.index,
                        timestamp_ms=vf.timestamp_ms,
                    )
                    if res is not None:
                        faces.append(res.face_rgb)
                        frame_indices.append(vf.index)
                        timestamps_ms.append(vf.timestamp_ms)
                        raw_results.append(res)

            landmark_features = None

        w, h = self.target_size
        faces_array = (
            np.stack(faces, axis=0)
            if faces
            else np.empty((0, h, w, 3), dtype=np.uint8)
        )

        return VideoPreprocessingOutput(
            faces_rgb=faces_array,
            landmark_features=landmark_features,
            frame_indices=frame_indices,
            timestamps_ms=timestamps_ms,
            total_frames_sampled=total_sampled,
            raw_results=raw_results,
        )
