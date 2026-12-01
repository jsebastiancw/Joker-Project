"""Automated tests for the OpenCV + MediaPipe preprocessing module."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing import (  # noqa: E402
    BoundingBox,
    FaceDetectorProcessor,
    FaceLandmarkResult,
    FaceLandmarkerProcessor,
    MediaLoadError,
    MediaPipePreprocessor,
    compute_geometric_features,
    compute_temporal_landmark_features,
    extract_video_frames,
    load_image_rgb,
    normalize_for_efficientnet,
)
from src.preprocessing.face_processor import _pad_and_crop  # noqa: E402


def _make_synthetic_video(path: Path, num_frames: int = 30, fps: float = 10.0) -> None:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (320, 240))
    assert writer.isOpened(), "OpenCV VideoWriter failed to open"
    for i in range(num_frames):
        frame = np.full((240, 320, 3), fill_value=(i * 7) % 255, dtype=np.uint8)
        writer.write(frame)
    writer.release()


class TestMediaPipePreprocessing(unittest.TestCase):
    def test_pad_and_crop_clamps_and_resizes(self) -> None:
        img = np.zeros((200, 300, 3), dtype=np.uint8)
        bbox = BoundingBox(x1=5, y1=10, x2=105, y2=110)
        res = _pad_and_crop(img, bbox, margin=0.25, target_size=(380, 380))
        self.assertIsNotNone(res)
        crop, padded = res
        self.assertEqual(crop.shape, (380, 380, 3))
        self.assertEqual(padded.x1, 0)  # clamped
        self.assertEqual(padded.y1, 0)  # clamped
        self.assertEqual(padded.x2, 130)
        self.assertEqual(padded.y2, 135)

    def test_normalize_for_efficientnet_shapes(self) -> None:
        single = np.full((380, 380, 3), 128, dtype=np.uint8)
        norm_single = normalize_for_efficientnet(single)
        self.assertEqual(norm_single.shape, (3, 380, 380))
        self.assertEqual(norm_single.dtype, np.float32)

        seq = np.full((4, 380, 380, 3), 128, dtype=np.uint8)
        norm_seq = normalize_for_efficientnet(seq)
        self.assertEqual(norm_seq.shape, (4, 3, 380, 380))
        self.assertEqual(norm_seq.dtype, np.float32)

    def test_geometric_and_temporal_features(self) -> None:
        rng = np.random.default_rng(42)
        lm1 = rng.uniform(0.2, 0.8, size=(478, 3)).astype(np.float32)
        lm2 = lm1 + 0.01

        g1 = compute_geometric_features(lm1)
        g2 = compute_geometric_features(lm2)
        self.assertEqual(g1.shape, (9,))
        self.assertTrue(np.all(np.isfinite(g1)))

        dummy_crop = np.zeros((380, 380, 3), dtype=np.uint8)
        bbox = BoundingBox(0, 0, 100, 100)
        r1 = FaceLandmarkResult(dummy_crop, bbox, bbox, lm1, g1, frame_index=0, timestamp_ms=0)
        r2 = FaceLandmarkResult(dummy_crop, bbox, bbox, lm2, g2, frame_index=1, timestamp_ms=100)

        temporal = compute_temporal_landmark_features([r1, r2])
        self.assertEqual(temporal.shape, (2, 3))
        self.assertTrue(np.allclose(temporal[0], 0.0))
        self.assertTrue(np.all(np.isfinite(temporal)))

    def test_error_handling_for_missing_and_corrupt_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            with self.assertRaises(FileNotFoundError):
                load_image_rgb(tmp_dir / "does_not_exist.jpg")

            corrupt = tmp_dir / "corrupt.jpg"
            corrupt.write_bytes(b"not an image")
            with self.assertRaises(MediaLoadError):
                load_image_rgb(corrupt)

    def test_video_frame_extraction_modes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            vid_path = Path(tmp) / "test.mp4"
            _make_synthetic_video(vid_path, num_frames=30, fps=10.0)

            interval_frames = list(
                extract_video_frames(vid_path, sample_fps=2.0, max_frames=10)
            )
            self.assertEqual(len(interval_frames), 6)
            ts = [f.timestamp_ms for f in interval_frames]
            self.assertEqual(ts, sorted(set(ts)))  # strictly increasing

            uniform_frames = list(
                extract_video_frames(vid_path, max_frames=5, uniform_sample=True)
            )
            self.assertEqual(len(uniform_frames), 5)

    def test_mediapipe_face_detector_and_landmarker_no_face(self) -> None:
        blank_rgb = np.zeros((480, 640, 3), dtype=np.uint8)

        with FaceDetectorProcessor(running_mode="image") as det:
            self.assertIsNone(det.detect_and_crop(blank_rgb))

        with FaceLandmarkerProcessor(running_mode="image") as lm:
            self.assertIsNone(lm.process_frame(blank_rgb))

    def test_end_to_end_pipeline_image_and_video(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            img_path = tmp_dir / "blank.png"
            cv2.imwrite(str(img_path), np.zeros((480, 640, 3), dtype=np.uint8))

            vid_path = tmp_dir / "blank.mp4"
            _make_synthetic_video(vid_path, num_frames=15, fps=10.0)

            for use_landmarks in (False, True):
                pre = MediaPipePreprocessor(use_landmarks=use_landmarks)
                img_out = pre.process_image(img_path)
                self.assertFalse(img_out.face_found)
                self.assertIsNone(img_out.face_rgb)

                vid_out = pre.process_video(vid_path, sample_fps=5.0, max_frames=5)
                self.assertEqual(vid_out.total_frames_sampled, 5)
                self.assertEqual(vid_out.num_faces_detected, 0)
                self.assertEqual(vid_out.faces_rgb.shape, (0, 380, 380, 3))


if __name__ == "__main__":
    unittest.main(verbosity=2)
