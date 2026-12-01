"""MediaPipe face detection, padded cropping, and facial landmark analysis.

Implements both stages from the Joker Project specification using the modern
MediaPipe Tasks API (``mediapipe.tasks.python.vision``):

- **Stage 1 (Must-Have):** ``FaceDetectorProcessor`` detects faces, applies
  configurable margin padding (to preserve deepfake boundary artifacts along
  the jawline/hairline), and resizes crops to ``380x380`` for EfficientNet-B4.
- **Stage 2 (Should-Have):** ``FaceLandmarkerProcessor`` extracts 478 3D
  landmarks (plus optional blendshapes), derives the padded face crop in a
  single pass, and computes compact geometric & temporal features for LSTM
  feature fusion.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Sequence

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

from .model_downloader import DEFAULT_MODELS_DIR, ensure_model

SelectionStrategy = Literal["largest", "highest_confidence"]
RunningModeName = Literal["image", "video"]

# Key MediaPipe 478-point Face Landmarker indices
LEFT_EYE_INDICES = (33, 160, 158, 133, 153, 144)
RIGHT_EYE_INDICES = (362, 385, 387, 263, 373, 380)
MOUTH_OUTER_LEFT = 61
MOUTH_OUTER_RIGHT = 291
MOUTH_INNER_TOP = 13
MOUTH_INNER_BOTTOM = 14
NOSE_TIP = 1
CHIN = 152
FOREHEAD = 10
LEFT_CHEEK = 234
RIGHT_CHEEK = 454
LEFT_EYE_OUTER = 33
RIGHT_EYE_OUTER = 263

# Compact subset of stable structural landmarks for frame-to-frame motion/jitter
KEY_TEMPORAL_LANDMARKS = (
    NOSE_TIP,
    CHIN,
    FOREHEAD,
    LEFT_EYE_OUTER,
    RIGHT_EYE_OUTER,
    MOUTH_OUTER_LEFT,
    MOUTH_OUTER_RIGHT,
    MOUTH_INNER_TOP,
    MOUTH_INNER_BOTTOM,
    LEFT_CHEEK,
    RIGHT_CHEEK,
)


@dataclass(frozen=True)
class BoundingBox:
    """Pixel-space bounding box ``[x1, y1, x2, y2)``."""

    x1: int
    y1: int
    x2: int
    y2: int

    @property
    def width(self) -> int:
        return max(0, self.x2 - self.x1)

    @property
    def height(self) -> int:
        return max(0, self.y2 - self.y1)

    @property
    def area(self) -> int:
        return self.width * self.height


@dataclass
class FaceCropResult:
    """Output of face detection and cropping for a single frame."""

    face_rgb: np.ndarray
    bbox: BoundingBox
    padded_bbox: BoundingBox
    confidence: float
    frame_index: int = 0
    timestamp_ms: int = 0


@dataclass
class FaceLandmarkResult:
    """Output of face landmarker processing for a single frame."""

    face_rgb: np.ndarray
    bbox: BoundingBox
    padded_bbox: BoundingBox
    landmarks: np.ndarray  # Shape: (478, 3), normalized (x, y, z)
    geometric_features: np.ndarray  # Shape: (9,), compact geometric descriptors
    blendshapes: np.ndarray | None = None  # Shape: (52,) if enabled
    frame_index: int = 0
    timestamp_ms: int = 0

    def combined_feature_vector(self) -> np.ndarray:
        """Return geometric features concatenated with blendshapes (if present)."""
        if self.blendshapes is None:
            return self.geometric_features
        return np.concatenate([self.geometric_features, self.blendshapes], axis=0)


def _pad_and_crop(
    image_rgb: np.ndarray,
    bbox: BoundingBox,
    margin: float,
    target_size: tuple[int, int] | None,
) -> tuple[np.ndarray, BoundingBox] | None:
    """Expand ``bbox`` by ``margin`` on each side, clamp to image bounds, and resize."""
    h, w = image_rgb.shape[:2]
    pad_w = int(round(bbox.width * margin))
    pad_h = int(round(bbox.height * margin))

    padded = BoundingBox(
        x1=max(0, bbox.x1 - pad_w),
        y1=max(0, bbox.y1 - pad_h),
        x2=min(w, bbox.x2 + pad_w),
        y2=min(h, bbox.y2 + pad_h),
    )
    if padded.width <= 0 or padded.height <= 0:
        return None

    crop = image_rgb[padded.y1 : padded.y2, padded.x1 : padded.x2]
    if crop.size == 0:
        return None

    if target_size is not None:
        interp = (
            cv2.INTER_AREA
            if (crop.shape[1] > target_size[0] or crop.shape[0] > target_size[1])
            else cv2.INTER_CUBIC
        )
        crop = cv2.resize(crop, target_size, interpolation=interp)

    return crop, padded


def _to_running_mode(mode: RunningModeName) -> vision.RunningMode:
    if mode == "image":
        return vision.RunningMode.IMAGE
    if mode == "video":
        return vision.RunningMode.VIDEO
    raise ValueError(f"Unsupported running_mode '{mode}'. Expected 'image' or 'video'.")


def _eye_aspect_ratio(pts_xy: np.ndarray, indices: tuple[int, ...]) -> float:
    p1, p2, p3, p4, p5, p6 = (pts_xy[i] for i in indices)
    vertical_1 = float(np.linalg.norm(p2 - p6))
    vertical_2 = float(np.linalg.norm(p3 - p5))
    horizontal = float(np.linalg.norm(p1 - p4)) + 1e-6
    return (vertical_1 + vertical_2) / (2.0 * horizontal)


def compute_geometric_features(landmarks: np.ndarray) -> np.ndarray:
    """Compute a 9-dim normalized geometric feature vector from 478 landmarks.

    Features:
      0. Left Eye Aspect Ratio (EAR)
      1. Right Eye Aspect Ratio (EAR)
      2. Mean EAR
      3. Mouth Aspect Ratio (MAR)
      4. Inter-ocular distance (normalized image units)
      5. Face width-to-height ratio
      6. Nose-to-eye-center vertical offset (pitch proxy, scale-normalized)
      7. Left/right cheek distance asymmetry (yaw proxy)
      8. Eye-line roll angle in radians
    """
    pts_xy = landmarks[:, :2]

    left_ear = _eye_aspect_ratio(pts_xy, LEFT_EYE_INDICES)
    right_ear = _eye_aspect_ratio(pts_xy, RIGHT_EYE_INDICES)
    mean_ear = 0.5 * (left_ear + right_ear)

    mouth_w = float(np.linalg.norm(pts_xy[MOUTH_OUTER_RIGHT] - pts_xy[MOUTH_OUTER_LEFT])) + 1e-6
    mouth_h = float(np.linalg.norm(pts_xy[MOUTH_INNER_BOTTOM] - pts_xy[MOUTH_INNER_TOP]))
    mar = mouth_h / mouth_w

    left_eye = pts_xy[LEFT_EYE_OUTER]
    right_eye = pts_xy[RIGHT_EYE_OUTER]
    eye_vec = right_eye - left_eye
    iod = float(np.linalg.norm(eye_vec)) + 1e-6

    face_w = float(np.linalg.norm(pts_xy[RIGHT_CHEEK] - pts_xy[LEFT_CHEEK]))
    face_h = float(np.linalg.norm(pts_xy[CHIN] - pts_xy[FOREHEAD])) + 1e-6
    wh_ratio = face_w / face_h

    eye_mid = 0.5 * (left_eye + right_eye)
    nose = pts_xy[NOSE_TIP]
    pitch_proxy = float((nose[1] - eye_mid[1]) / iod)

    d_left = float(np.linalg.norm(nose - pts_xy[LEFT_CHEEK]))
    d_right = float(np.linalg.norm(nose - pts_xy[RIGHT_CHEEK]))
    yaw_proxy = (d_right - d_left) / (d_right + d_left + 1e-6)

    roll_rad = float(np.arctan2(eye_vec[1], eye_vec[0]))

    return np.array(
        [
            left_ear,
            right_ear,
            mean_ear,
            mar,
            iod,
            wh_ratio,
            pitch_proxy,
            yaw_proxy,
            roll_rad,
        ],
        dtype=np.float32,
    )


def compute_temporal_landmark_features(
    results: Sequence[FaceLandmarkResult],
) -> np.ndarray:
    """Compute per-frame temporal motion features ``(T, 3)`` across a video sequence.

    For each frame ``t``, computes scale-normalized displacement of key facial
    landmarks relative to frame ``t - 1``:
      0. Mean L2 landmark velocity (normalized by inter-ocular distance)
      1. Max L2 landmark velocity (captures sudden warping/glitches)
      2. EAR delta (blink transition speed)
    Frame 0 is zero-padded.
    """
    n = len(results)
    temporal = np.zeros((n, 3), dtype=np.float32)
    if n <= 1:
        return temporal

    key_idx = np.array(KEY_TEMPORAL_LANDMARKS, dtype=np.int64)
    for t in range(1, n):
        prev_pts = results[t - 1].landmarks[key_idx, :2]
        curr_pts = results[t].landmarks[key_idx, :2]
        iod = max(float(results[t].geometric_features[4]), 1e-4)

        # Center around nose tip (index 0 in KEY_TEMPORAL_LANDMARKS) to isolate
        # internal facial deformation from global camera translation.
        prev_rel = prev_pts - prev_pts[0]
        curr_rel = curr_pts - curr_pts[0]
        disp = np.linalg.norm(curr_rel - prev_rel, axis=1) / iod

        ear_delta = abs(
            float(results[t].geometric_features[2] - results[t - 1].geometric_features[2])
        )
        temporal[t, 0] = float(np.mean(disp))
        temporal[t, 1] = float(np.max(disp))
        temporal[t, 2] = ear_delta

    return temporal


class FaceDetectorProcessor:
    """MediaPipe Face Detector wrapper for padded face cropping (Stage 1 / MVP)."""

    def __init__(
        self,
        *,
        model_path: str | Path | None = None,
        models_dir: str | Path = DEFAULT_MODELS_DIR,
        running_mode: RunningModeName = "image",
        min_detection_confidence: float = 0.5,
        margin: float = 0.25,
        target_size: tuple[int, int] | None = (380, 380),
        selection_strategy: SelectionStrategy = "largest",
    ) -> None:
        resolved_model = (
            Path(model_path)
            if model_path is not None
            else ensure_model("face_detector", models_dir=models_dir)
        )
        self.running_mode = running_mode
        self.margin = margin
        self.target_size = target_size
        self.selection_strategy = selection_strategy
        self._last_timestamp_ms = -1

        options = vision.FaceDetectorOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(resolved_model)),
            running_mode=_to_running_mode(running_mode),
            min_detection_confidence=min_detection_confidence,
        )
        self._detector = vision.FaceDetector.create_from_options(options)

    def detect_and_crop(
        self,
        image_rgb: np.ndarray,
        *,
        frame_index: int = 0,
        timestamp_ms: int | None = None,
    ) -> FaceCropResult | None:
        """Detect the primary face in an RGB frame and return its padded crop."""
        if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
            raise ValueError(f"Expected RGB image with shape (H, W, 3), got {image_rgb.shape}")

        contiguous = np.ascontiguousarray(image_rgb, dtype=np.uint8)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=contiguous)

        if self.running_mode == "video":
            ts = (
                self._last_timestamp_ms + 1
                if timestamp_ms is None or timestamp_ms <= self._last_timestamp_ms
                else int(timestamp_ms)
            )
            self._last_timestamp_ms = ts
            detection_result = self._detector.detect_for_video(mp_image, ts)
        else:
            ts = int(timestamp_ms or 0)
            detection_result = self._detector.detect(mp_image)

        detections = detection_result.detections
        if not detections:
            return None

        best_det = self._select_detection(detections)
        raw_box = best_det.bounding_box
        bbox = BoundingBox(
            x1=int(raw_box.origin_x),
            y1=int(raw_box.origin_y),
            x2=int(raw_box.origin_x + raw_box.width),
            y2=int(raw_box.origin_y + raw_box.height),
        )
        cropped = _pad_and_crop(contiguous, bbox, self.margin, self.target_size)
        if cropped is None:
            return None

        face_rgb, padded_bbox = cropped
        confidence = float(best_det.categories[0].score) if best_det.categories else 0.0
        return FaceCropResult(
            face_rgb=face_rgb,
            bbox=bbox,
            padded_bbox=padded_bbox,
            confidence=confidence,
            frame_index=frame_index,
            timestamp_ms=ts,
        )

    def _select_detection(self, detections):
        if self.selection_strategy == "highest_confidence":
            return max(
                detections,
                key=lambda d: float(d.categories[0].score) if d.categories else 0.0,
            )
        return max(
            detections,
            key=lambda d: int(d.bounding_box.width) * int(d.bounding_box.height),
        )

    def close(self) -> None:
        self._detector.close()

    def __enter__(self) -> FaceDetectorProcessor:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()


class FaceLandmarkerProcessor:
    """MediaPipe Face Landmarker wrapper (Stage 2 / Should-Have).

    Performs single-pass face cropping (via landmark bounds) and extracts 478
    3D facial landmarks + compact geometric features (+ optional blendshapes).
    """

    def __init__(
        self,
        *,
        model_path: str | Path | None = None,
        models_dir: str | Path = DEFAULT_MODELS_DIR,
        running_mode: RunningModeName = "image",
        min_face_detection_confidence: float = 0.5,
        min_face_presence_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        output_face_blendshapes: bool = True,
        margin: float = 0.25,
        target_size: tuple[int, int] | None = (380, 380),
    ) -> None:
        resolved_model = (
            Path(model_path)
            if model_path is not None
            else ensure_model("face_landmarker", models_dir=models_dir)
        )
        self.running_mode = running_mode
        self.margin = margin
        self.target_size = target_size
        self.output_face_blendshapes = output_face_blendshapes
        self._last_timestamp_ms = -1

        options = vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(resolved_model)),
            running_mode=_to_running_mode(running_mode),
            num_faces=1,
            min_face_detection_confidence=min_face_detection_confidence,
            min_face_presence_confidence=min_face_presence_confidence,
            min_tracking_confidence=min_tracking_confidence,
            output_face_blendshapes=output_face_blendshapes,
        )
        self._landmarker = vision.FaceLandmarker.create_from_options(options)

    def process_frame(
        self,
        image_rgb: np.ndarray,
        *,
        frame_index: int = 0,
        timestamp_ms: int | None = None,
    ) -> FaceLandmarkResult | None:
        """Extract face crop, 478 3D landmarks, and geometric features."""
        if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
            raise ValueError(f"Expected RGB image with shape (H, W, 3), got {image_rgb.shape}")

        contiguous = np.ascontiguousarray(image_rgb, dtype=np.uint8)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=contiguous)

        if self.running_mode == "video":
            ts = (
                self._last_timestamp_ms + 1
                if timestamp_ms is None or timestamp_ms <= self._last_timestamp_ms
                else int(timestamp_ms)
            )
            self._last_timestamp_ms = ts
            result = self._landmarker.detect_for_video(mp_image, ts)
        else:
            ts = int(timestamp_ms or 0)
            result = self._landmarker.detect(mp_image)

        if not result.face_landmarks:
            return None

        raw_landmarks = result.face_landmarks[0]
        landmarks = np.array(
            [[lm.x, lm.y, lm.z] for lm in raw_landmarks],
            dtype=np.float32,
        )

        h, w = contiguous.shape[:2]
        xs = np.clip(landmarks[:, 0] * w, 0, w - 1)
        ys = np.clip(landmarks[:, 1] * h, 0, h - 1)
        bbox = BoundingBox(
            x1=int(np.floor(xs.min())),
            y1=int(np.floor(ys.min())),
            x2=int(np.ceil(xs.max())),
            y2=int(np.ceil(ys.max())),
        )

        cropped = _pad_and_crop(contiguous, bbox, self.margin, self.target_size)
        if cropped is None:
            return None
        face_rgb, padded_bbox = cropped

        geometric = compute_geometric_features(landmarks)
        blendshapes = None
        if self.output_face_blendshapes and result.face_blendshapes:
            blendshapes = np.array(
                [cat.score for cat in result.face_blendshapes[0]],
                dtype=np.float32,
            )

        return FaceLandmarkResult(
            face_rgb=face_rgb,
            bbox=bbox,
            padded_bbox=padded_bbox,
            landmarks=landmarks,
            geometric_features=geometric,
            blendshapes=blendshapes,
            frame_index=frame_index,
            timestamp_ms=ts,
        )

    def close(self) -> None:
        self._landmarker.close()

    def __enter__(self) -> FaceLandmarkerProcessor:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()


def draw_debug_overlay(
    image_rgb: np.ndarray,
    result: FaceCropResult | FaceLandmarkResult,
) -> np.ndarray:
    """Return a copy of ``image_rgb`` with bounding boxes (and landmarks) drawn."""
    vis = image_rgb.copy()
    cv2.rectangle(
        vis,
        (result.bbox.x1, result.bbox.y1),
        (result.bbox.x2, result.bbox.y2),
        (0, 255, 0),
        2,
    )
    cv2.rectangle(
        vis,
        (result.padded_bbox.x1, result.padded_bbox.y1),
        (result.padded_bbox.x2, result.padded_bbox.y2),
        (255, 165, 0),
        2,
    )

    if isinstance(result, FaceLandmarkResult):
        h, w = vis.shape[:2]
        for x_norm, y_norm, _ in result.landmarks:
            px = int(round(x_norm * w))
            py = int(round(y_norm * h))
            if 0 <= px < w and 0 <= py < h:
                cv2.circle(vis, (px, py), 1, (0, 200, 255), -1)

    return vis
