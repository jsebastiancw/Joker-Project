"""OpenCV-based image loading and video frame extraction utilities."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np


class MediaLoadError(RuntimeError):
    """Raised when an image or video file cannot be opened or decoded."""


@dataclass(frozen=True)
class VideoFrame:
    """A single decoded video frame with its index and timestamp."""

    index: int
    timestamp_ms: int
    image_rgb: np.ndarray


def load_image_rgb(image_path: str | Path) -> np.ndarray:
    """Load an image from disk as an RGB ``uint8`` NumPy array.

    Raises:
        FileNotFoundError: If the file does not exist.
        MediaLoadError: If OpenCV cannot decode the image.
    """
    path = Path(image_path)
    if not path.is_file():
        raise FileNotFoundError(f"Image file not found: {path}")

    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None or bgr.size == 0:
        raise MediaLoadError(f"Failed to decode image (file may be corrupted): {path}")

    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def extract_video_frames(
    video_path: str | Path,
    *,
    sample_fps: float | None = 2.0,
    max_frames: int | None = 32,
    uniform_sample: bool = False,
) -> Iterator[VideoFrame]:
    """Yield RGB frames from a video file using OpenCV.

    Two sampling modes are supported:
      1. **Interval sampling** (``uniform_sample=False``, default): samples
         frames approximately every ``1 / sample_fps`` seconds, up to
         ``max_frames`` frames. If ``sample_fps`` is ``None``, every frame is
         yielded (up to ``max_frames``).
      2. **Uniform sampling** (``uniform_sample=True``): evenly picks
         ``max_frames`` frames across the entire duration of the video (useful
         when preparing fixed-length sequences for an LSTM).

    Raises:
        FileNotFoundError: If the video file does not exist.
        MediaLoadError: If OpenCV cannot open the video or no frames exist.
    """
    path = Path(video_path)
    if not path.is_file():
        raise FileNotFoundError(f"Video file not found: {path}")

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        raise MediaLoadError(f"Failed to open video (file may be corrupted): {path}")

    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if fps <= 0.0:
            fps = 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

        if uniform_sample and max_frames is not None and total_frames > 0:
            count = min(max_frames, total_frames)
            target_indices = set(
                int(round(i)) for i in np.linspace(0, total_frames - 1, num=count)
            )
            step = 1
        else:
            target_indices = None
            if sample_fps is not None and sample_fps > 0:
                step = max(1, int(round(fps / sample_fps)))
            else:
                step = 1

        frame_idx = 0
        yielded = 0
        last_ts_ms = -1

        while True:
            ok, bgr = cap.read()
            if not ok or bgr is None:
                break

            should_take = (
                (frame_idx in target_indices)
                if target_indices is not None
                else (frame_idx % step == 0)
            )

            if should_take:
                raw_ts = cap.get(cv2.CAP_PROP_POS_MSEC)
                ts_ms = int(round(raw_ts)) if raw_ts and raw_ts > 0 else int(
                    round((frame_idx / fps) * 1000.0)
                )
                # MediaPipe VIDEO mode requires strictly increasing timestamps.
                if ts_ms <= last_ts_ms:
                    ts_ms = last_ts_ms + 1
                last_ts_ms = ts_ms

                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                yield VideoFrame(index=frame_idx, timestamp_ms=ts_ms, image_rgb=rgb)
                yielded += 1

                if max_frames is not None and yielded >= max_frames:
                    break

            frame_idx += 1

        if yielded == 0:
            raise MediaLoadError(f"No readable frames found in video: {path}")
    finally:
        cap.release()
