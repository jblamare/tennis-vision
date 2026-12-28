"""Unit tests for motion-based rally segmentation."""

from __future__ import annotations

import numpy as np

from tennis_vision.indexing.segmentation import SegmentationConfig, segment_from_motion_series


def test_segments_two_rallies_with_dead_time() -> None:
    fps = 30.0
    sample_rate = 4.0
    duration_sec = 30.0
    timestamps = np.arange(0.0, duration_sec, 1.0 / sample_rate)
    motion = np.full_like(timestamps, 0.004)

    # Rally 1: 3s..9s
    motion[(timestamps >= 3.0) & (timestamps <= 9.0)] = 0.08
    # Rally 2: 18s..24s
    motion[(timestamps >= 18.0) & (timestamps <= 24.0)] = 0.09

    cfg = SegmentationConfig(
        analysis_fps=sample_rate,
        min_motion_floor=0.02,
        merge_gap_sec=2.0,
        min_rally_sec=1.5,
        pad_sec=0.5,
    )
    rallies = segment_from_motion_series(timestamps, motion, duration_sec, fps, config=cfg)

    assert len(rallies) == 2
    assert rallies[0].rally_id == 1
    assert 1.5 <= rallies[0].start_sec <= 3.5
    assert 8.5 <= rallies[0].end_sec <= 10.5
    assert rallies[1].rally_id == 2
    assert 16.5 <= rallies[1].start_sec <= 18.5
    assert 23.5 <= rallies[1].end_sec <= 25.5


def test_short_continuous_clip_fallback() -> None:
    fps = 30.0
    duration_sec = 6.0
    timestamps = np.arange(0.0, duration_sec, 0.25)
    # Nearly uniform low motion (above 1e-3 floor) that wouldn't trigger hysteresis
    motion = np.full_like(timestamps, 0.005)
    motion[len(motion) // 2] = 0.01

    rallies = segment_from_motion_series(timestamps, motion, duration_sec, fps)

    assert len(rallies) == 1
    assert rallies[0].rally_id == 1
    assert rallies[0].start_sec == 0.0
    assert rallies[0].end_sec == duration_sec
    assert rallies[0].duration_sec == duration_sec


def test_short_clip_with_end_spike_keeps_full_clip() -> None:
    fps = 30.0
    duration_sec = 7.0
    timestamps = np.arange(0.0, duration_sec, 0.25)
    # Low baseline serve motion during 0..4s, huge walk-to-camera spike during 4.5..7s
    motion = np.full_like(timestamps, 0.005)
    motion[timestamps >= 4.5] = 0.15

    rallies = segment_from_motion_series(timestamps, motion, duration_sec, fps)

    assert len(rallies) == 1
    assert rallies[0].rally_id == 1
    assert rallies[0].start_sec == 0.0
    assert rallies[0].end_sec == duration_sec
