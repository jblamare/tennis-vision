"""Motion-based rally vs. dead-time segmentation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from tennis_vision.indexing.video import iter_sampled_frames
from tennis_vision.schemas import RallySegment, VideoMetadata


@dataclass(frozen=True)
class SegmentationConfig:
    """Parameters for hysteresis motion-based rally segmentation."""

    analysis_fps: float = 4.0
    downscale_width: int = 320
    smooth_window_sec: float = 0.75
    min_motion_floor: float = 0.008
    iqr_factor: float = 0.35
    hysteresis_ratio: float = 0.65
    merge_gap_sec: float = 2.0
    min_rally_sec: float = 1.5
    pad_sec: float = 0.5
    short_clip_sec: float = 15.0


def _merge_intervals(intervals: list[tuple[float, float]], max_gap: float) -> list[tuple[float, float]]:
    if not intervals:
        return []
    ordered = sorted(intervals)
    merged: list[tuple[float, float]] = [ordered[0]]
    for start, end in ordered[1:]:
        prev_start, prev_end = merged[-1]
        if start - prev_end <= max_gap:
            merged[-1] = (prev_start, max(prev_end, end))
        else:
            merged.append((start, end))
    return merged


def _build_segment(
    rally_id: int,
    start_sec: float,
    end_sec: float,
    timestamps: np.ndarray,
    motion: np.ndarray,
    fps: float,
) -> RallySegment:
    mask = (timestamps >= start_sec) & (timestamps <= end_sec)
    if np.any(mask):
        mean_motion = float(np.mean(motion[mask]))
        peak_motion = float(np.max(motion[mask]))
    else:
        mean_motion = float(np.mean(motion)) if len(motion) else 0.0
        peak_motion = float(np.max(motion)) if len(motion) else 0.0

    start_frame = round(start_sec * fps)
    end_frame = round(end_sec * fps)
    return RallySegment(
        rally_id=rally_id,
        start_sec=round(start_sec, 3),
        end_sec=round(end_sec, 3),
        duration_sec=round(max(0.0, end_sec - start_sec), 3),
        start_frame=start_frame,
        end_frame=end_frame,
        mean_motion=round(mean_motion, 6),
        peak_motion=round(peak_motion, 6),
    )


def segment_from_motion_series(
    timestamps: np.ndarray,
    motion: np.ndarray,
    duration_sec: float,
    fps: float,
    config: SegmentationConfig | None = None,
) -> list[RallySegment]:
    """Segment active-play intervals from a 1D motion energy time series."""
    cfg = config or SegmentationConfig()
    ts = np.asarray(timestamps, dtype=np.float64)
    mot = np.asarray(motion, dtype=np.float64)

    if len(ts) == 0 or len(mot) == 0 or duration_sec <= 0.0:
        return []
    if len(ts) != len(mot):
        raise ValueError("timestamps and motion must have equal length")

    if duration_sec <= cfg.short_clip_sec:
        return [_build_segment(1, 0.0, duration_sec, ts, mot, fps)]

    if len(ts) > 1:
        dt = float(np.median(np.diff(ts)))
        sample_rate = 1.0 / dt if dt > 0 else cfg.analysis_fps
    else:
        sample_rate = cfg.analysis_fps

    win = max(1, round(cfg.smooth_window_sec * sample_rate))
    if win > 1 and len(mot) >= win:
        kernel = np.ones(win, dtype=np.float64) / win
        smoothed = np.convolve(mot, kernel, mode="same")
    else:
        smoothed = mot.copy()

    q25, median, q75 = np.percentile(smoothed, [25, 50, 75])
    iqr = float(q75 - q25)
    high = max(cfg.min_motion_floor, float(median) + cfg.iqr_factor * iqr)
    low = high * cfg.hysteresis_ratio

    # Hysteresis state machine
    active = np.zeros(len(smoothed), dtype=bool)
    is_on = False
    for i, val in enumerate(smoothed):
        if not is_on and val >= high:
            is_on = True
        elif is_on and val < low:
            is_on = False
        active[i] = is_on

    # Extract raw active intervals
    raw_intervals: list[tuple[float, float]] = []
    start_idx: int | None = None
    for i, flag in enumerate(active):
        if flag and start_idx is None:
            start_idx = i
        elif not flag and start_idx is not None:
            raw_intervals.append((float(ts[start_idx]), float(ts[i - 1])))
            start_idx = None
    if start_idx is not None:
        raw_intervals.append((float(ts[start_idx]), float(ts[-1])))

    merged = _merge_intervals(raw_intervals, max_gap=cfg.merge_gap_sec)
    filtered = [(s, e) for s, e in merged if (e - s) >= cfg.min_rally_sec]
    padded = [
        (max(0.0, s - cfg.pad_sec), min(duration_sec, e + cfg.pad_sec)) for s, e in filtered
    ]
    final_intervals = _merge_intervals(padded, max_gap=0.0)

    total_coverage = sum(e - s for s, e in final_intervals)
    max_motion = float(np.max(mot))
    if not final_intervals or (
        duration_sec <= cfg.short_clip_sec
        and total_coverage < 0.25 * duration_sec
        and max_motion > 1e-3
    ):
        return [_build_segment(1, 0.0, duration_sec, ts, mot, fps)]

    return [
        _build_segment(idx, start, end, ts, mot, fps)
        for idx, (start, end) in enumerate(final_intervals, start=1)
    ]


def segment_rallies(
    video_path: Path,
    meta: VideoMetadata,
    config: SegmentationConfig | None = None,
) -> list[RallySegment]:
    """Compute normalized frame-difference motion energy and segment rallies."""
    cfg = config or SegmentationConfig()
    timestamps: list[float] = []
    motion_vals: list[float] = []
    prev_gray: np.ndarray | None = None

    for _frame_idx, ts, frame_bgr in iter_sampled_frames(
        video_path, sample_fps=cfg.analysis_fps, meta=meta
    ):
        h, w = frame_bgr.shape[:2]
        if w > cfg.downscale_width:
            scale = cfg.downscale_width / float(w)
            resized = cv2.resize(frame_bgr, (cfg.downscale_width, max(1, round(h * scale))))
        else:
            resized = frame_bgr
        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)

        if prev_gray is not None:
            diff = cv2.absdiff(gray, prev_gray)
            timestamps.append(ts)
            motion_vals.append(float(np.mean(diff)) / 255.0)
        prev_gray = gray

    if not timestamps:
        return [
            RallySegment(
                rally_id=1,
                start_sec=0.0,
                end_sec=round(meta.duration_sec, 3),
                duration_sec=round(meta.duration_sec, 3),
                start_frame=0,
                end_frame=max(0, meta.frame_count - 1),
                mean_motion=0.0,
                peak_motion=0.0,
            )
        ]

    return segment_from_motion_series(
        timestamps=np.asarray(timestamps, dtype=np.float64),
        motion=np.asarray(motion_vals, dtype=np.float64),
        duration_sec=meta.duration_sec,
        fps=meta.fps,
        config=cfg,
    )
