"""Shared constants and Pydantic schemas for tennis-vision."""

from __future__ import annotations

from pydantic import BaseModel

COCO_KEYPOINTS: tuple[str, ...] = (
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
)

COCO_SKELETON: tuple[tuple[int, int], ...] = (
    (0, 1),
    (0, 2),
    (1, 3),
    (2, 4),
    (5, 6),
    (5, 7),
    (7, 9),
    (6, 8),
    (8, 10),
    (5, 11),
    (6, 12),
    (11, 12),
    (11, 13),
    (13, 15),
    (12, 14),
    (14, 16),
)


class VideoMetadata(BaseModel):
    """Basic metadata for an input video file."""

    path: str
    width: int
    height: int
    fps: float
    frame_count: int
    duration_sec: float


class RallySegment(BaseModel):
    """A detected active-play segment (rally or single point/serve)."""

    rally_id: int
    start_sec: float
    end_sec: float
    duration_sec: float
    start_frame: int
    end_frame: int
    mean_motion: float
    peak_motion: float


class SessionMetadata(BaseModel):
    """Metadata saved alongside a cached Tier 1 session index."""

    session_id: str
    video_path: str
    width: int
    height: int
    fps: float
    frame_count: int
    duration_sec: float
    pose_model: str
    sample_fps: float
    indexed_at: str
    num_rallies: int
    num_pose_rows: int


class MetricStats(BaseModel):
    """Summary statistics for a kinematic metric over a segment."""

    mean: float | None
    min: float | None
    max: float | None
    std: float | None
    count: int


class KinematicsSummary(BaseModel):
    """Aggregated pose kinematics over a time window for one player."""

    session_id: str
    player: str
    start_sec: float
    end_sec: float
    num_frames: int
    left_knee_deg: MetricStats
    right_knee_deg: MetricStats
    left_elbow_deg: MetricStats
    right_elbow_deg: MetricStats
    left_shoulder_deg: MetricStats
    right_shoulder_deg: MetricStats
    torso_lean_deg: MetricStats
    hip_height_norm: MetricStats
    wrist_peak_height_norm: MetricStats
