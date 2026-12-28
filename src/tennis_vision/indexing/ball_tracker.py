"""Optional ball-tracking plugin interface (no-op default for MVP)."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

from pydantic import BaseModel


class BallDetection(BaseModel):
    """Single-frame ball detection / bounce estimate."""

    frame_idx: int
    timestamp_sec: float
    x: float
    y: float
    conf: float
    is_bounce: bool = False


class BallTracker(Protocol):
    """Plugin interface for lightweight ball trackers (e.g., TrackNet)."""

    def track_segment(
        self,
        video_path: Path,
        start_sec: float,
        end_sec: float,
        sample_fps: float,
    ) -> list[BallDetection]:
        """Track ball coordinates over the requested video interval."""


class NullBallTracker:
    """No-op ball tracker used when no ball model is configured."""

    def track_segment(
        self,
        video_path: Path,
        start_sec: float,
        end_sec: float,
        sample_fps: float,
    ) -> list[BallDetection]:
        del video_path, start_sec, end_sec, sample_fps
        return []
