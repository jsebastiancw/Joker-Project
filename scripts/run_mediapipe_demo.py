"""CLI demo for running the Joker Project MediaPipe preprocessing pipeline.

Examples:
    python scripts/run_mediapipe_demo.py path/to/photo.jpg --output-dir outputs/demo
    python scripts/run_mediapipe_demo.py path/to/video.mp4 --landmarks --sample-fps 2 --max-frames 16
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing import (  # noqa: E402
    MediaPipePreprocessor,
    draw_debug_overlay,
    load_image_rgb,
)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run MediaPipe face cropping & landmark extraction on an image or video."
    )
    parser.add_argument("input_path", type=Path, help="Path to an image or video file.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "mediapipe_demo",
        help="Directory to save cropped faces and debug overlays.",
    )
    parser.add_argument(
        "--landmarks",
        action="store_true",
        help="Use MediaPipe Face Landmarker (Stage 2) instead of Face Detector (Stage 1).",
    )
    parser.add_argument(
        "--margin",
        type=float,
        default=0.25,
        help="Fractional padding around face bounding box (default: 0.25).",
    )
    parser.add_argument(
        "--size",
        type=int,
        default=380,
        help="Square output crop size in pixels (default: 380 for EfficientNet-B4).",
    )
    parser.add_argument(
        "--sample-fps",
        type=float,
        default=2.0,
        help="Video sampling rate in frames per second (default: 2.0).",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=32,
        help="Maximum frames to sample from a video (default: 32).",
    )
    parser.add_argument(
        "--uniform",
        action="store_true",
        help="Uniformly sample --max-frames across the full video duration.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    preprocessor = MediaPipePreprocessor(
        use_landmarks=args.landmarks,
        margin=args.margin,
        target_size=(args.size, args.size),
    )

    if args.input_path.suffix.lower() in IMAGE_EXTENSIONS:
        result = preprocessor.process_image(args.input_path)
        if not result.face_found or result.face_rgb is None or result.raw_result is None:
            print(f"No face detected in {args.input_path}")
            return 1

        crop_path = args.output_dir / f"{args.input_path.stem}_face.png"
        cv2.imwrite(str(crop_path), cv2.cvtColor(result.face_rgb, cv2.COLOR_RGB2BGR))

        overlay = draw_debug_overlay(load_image_rgb(args.input_path), result.raw_result)
        overlay_path = args.output_dir / f"{args.input_path.stem}_overlay.png"
        cv2.imwrite(str(overlay_path), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))

        eff_arr = result.to_efficientnet_array()
        print(f"Face detected! Saved crop -> {crop_path}")
        print(f"Saved debug overlay -> {overlay_path}")
        print(f"EfficientNet-B4 input shape: {eff_arr.shape if eff_arr is not None else None}")
        if result.landmark_features is not None:
            print(f"Landmark feature vector shape: {result.landmark_features.shape}")
        return 0

    vid_result = preprocessor.process_video(
        args.input_path,
        sample_fps=args.sample_fps,
        max_frames=args.max_frames,
        uniform_sample=args.uniform,
    )
    print(
        f"Sampled {vid_result.total_frames_sampled} frames; "
        f"detected faces in {vid_result.num_faces_detected} frames."
    )
    if vid_result.num_faces_detected == 0:
        return 1

    for i, (frame_idx, face_rgb) in enumerate(
        zip(vid_result.frame_indices, vid_result.faces_rgb)
    ):
        out_path = args.output_dir / f"{args.input_path.stem}_f{frame_idx:05d}.png"
        cv2.imwrite(str(out_path), cv2.cvtColor(face_rgb, cv2.COLOR_RGB2BGR))
        if i == 0:
            first_crop = out_path

    eff_seq = vid_result.to_efficientnet_array()
    print(f"Saved {vid_result.num_faces_detected} face crops (first: {first_crop})")
    print(f"EfficientNet-B4 sequence shape: {eff_seq.shape}")
    if vid_result.landmark_features is not None:
        print(f"Landmark + temporal sequence shape: {vid_result.landmark_features.shape}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
