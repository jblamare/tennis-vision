"""OpenCV video probing and sequential frame sampling utilities."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np

from tennis_vision.schemas import VideoMetadata


def _open_capture(video_path: Path) -> cv2.VideoCapture:
    path = Path(video_path)
    if not path.exists():
        raise FileNotFoundError(f"Video file not found: {path}")
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV could not open video file: {path}")
    return cap


def probe_video(video_path: Path) -> VideoMetadata:
    """Read video dimensions, FPS, frame count, and duration via OpenCV."""
    path = Path(video_path).resolve()
    cap = _open_capture(path)
    try:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        if not np.isfinite(fps) or fps <= 0.0:
            raise ValueError(f"Invalid FPS ({fps}) reported for video: {path}")

        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if frame_count <= 0 or fps > 240.0:
            count = 0
            last_ms = 0.0
            while cap.grab():
                count += 1
                pos_ms = float(cap.get(cv2.CAP_PROP_POS_MSEC))
                last_ms = max(last_ms, pos_ms)
            frame_count = count
            if fps > 240.0 and last_ms > 0.0 and count > 1:
                fps = (count - 1) / (last_ms / 1000.0)
            elif fps > 240.0:
                raise ValueError(f"Unrealistic FPS ({fps}) reported for video: {path}")

        if width <= 0 or height <= 0 or frame_count <= 0:
            raise ValueError(
                f"Invalid video dimensions/length for {path}: "
                f"width={width}, height={height}, frame_count={frame_count}"
            )

        duration_sec = frame_count / fps
        return VideoMetadata(
            path=str(path),
            width=width,
            height=height,
            fps=fps,
            frame_count=frame_count,
            duration_sec=duration_sec,
        )
    finally:
        cap.release()


def iter_sampled_frames(
    video_path: Path,
    sample_fps: float,
    start_sec: float = 0.0,
    end_sec: float | None = None,
    meta: VideoMetadata | None = None,
) -> Iterator[tuple[int, float, np.ndarray]]:
    """Sequentially sample frames using grab()/retrieve() to avoid VFR seek drift."""
    video_meta = meta or probe_video(video_path)
    fps = video_meta.fps
    step = max(1, round(fps / sample_fps))
    start_frame = max(0, round(start_sec * fps))
    end_frame = (
        video_meta.frame_count - 1
        if end_sec is None
        else min(video_meta.frame_count - 1, round(end_sec * fps))
    )

    cap = _open_capture(Path(video_path))
    try:
        frame_idx = 0
        while frame_idx <= end_frame:
            grabbed = cap.grab()
            if not grabbed:
                break
            if frame_idx >= start_frame and (frame_idx - start_frame) % step == 0:
                ok, frame_bgr = cap.retrieve()
                if ok and frame_bgr is not None:
                    yield frame_idx, frame_idx / fps, frame_bgr
            frame_idx += 1
    finally:
        cap.release()


def extract_frames_at_timestamps(
    video_path: Path,
    timestamps_sec: list[float],
    meta: VideoMetadata | None = None,
) -> list[tuple[int, float, np.ndarray]]:
    """Return BGR frames closest to each requested timestamp, sorted by timestamp."""
    if not timestamps_sec:
        return []

    video_meta = meta or probe_video(video_path)
    fps = video_meta.fps
    max_frame = max(0, video_meta.frame_count - 1)
    sorted_targets = sorted(max(0.0, min(video_meta.duration_sec, float(t))) for t in timestamps_sec)
    target_frames = [min(max_frame, round(t * fps)) for t in sorted_targets]

    results: list[tuple[int, float, np.ndarray]] = []
    cap = _open_capture(Path(video_path))
    try:
        unique_needed = set(target_frames)
        last_needed = max(unique_needed)
        cached: dict[int, np.ndarray] = {}

        frame_idx = 0
        while frame_idx <= last_needed:
            if not cap.grab():
                break
            if frame_idx in unique_needed:
                ok, frame_bgr = cap.retrieve()
                if ok and frame_bgr is not None:
                    cached[frame_idx] = frame_bgr
            frame_idx += 1

        available_indices = sorted(cached)
        if not available_indices:
            return []

        for tf in target_frames:
            if tf in cached:
                chosen = tf
            else:
                chosen = min(available_indices, key=lambda idx: abs(idx - tf))
            results.append((chosen, chosen / fps, cached[chosen].copy()))
    finally:
        cap.release()

    return results
