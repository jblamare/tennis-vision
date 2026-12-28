"""Tier 1 pre-indexing orchestrator: video -> rallies + poses -> Parquet/DuckDB."""

from __future__ import annotations

import re
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from tennis_vision.indexing.ball_tracker import BallTracker, NullBallTracker
from tennis_vision.indexing.pose import extract_poses_for_rallies
from tennis_vision.indexing.segmentation import SegmentationConfig, segment_rallies
from tennis_vision.indexing.video import probe_video
from tennis_vision.schemas import RallySegment, SessionMetadata
from tennis_vision.store import SessionStore, empty_ball_df


def _sanitize_session_id(name: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", name.strip()).strip("_")
    return cleaned or "session"


def _build_rallies_df(rallies: list[RallySegment], poses_df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for rally in rallies:
        record: dict[str, object] = rally.model_dump()
        if poses_df.empty:
            record.update(
                {
                    "near_mean_x": np.nan,
                    "near_mean_y": np.nan,
                    "far_mean_x": np.nan,
                    "far_mean_y": np.nan,
                    "num_pose_frames": 0,
                }
            )
        else:
            sub = poses_df[poses_df["rally_id"] == rally.rally_id]
            near = sub[sub["player_role"] == "near"]
            far = sub[sub["player_role"] == "far"]
            record.update(
                {
                    "near_mean_x": float(near["court_x_norm"].mean()) if not near.empty else np.nan,
                    "near_mean_y": float(near["court_y_norm"].mean()) if not near.empty else np.nan,
                    "far_mean_x": float(far["court_x_norm"].mean()) if not far.empty else np.nan,
                    "far_mean_y": float(far["court_y_norm"].mean()) if not far.empty else np.nan,
                    "num_pose_frames": int(sub["frame_idx"].nunique()),
                }
            )
        rows.append(record)
    return pd.DataFrame(rows)


def index_video(
    video_path: Path,
    session_id: str | None = None,
    *,
    data_dir: Path | None = None,
    pose_model: str = "yolo26s-pose.pt",
    pose_fps: float = 10.0,
    imgsz: int = 960,
    tracker: str = "botsort.yaml",
    models_dir: Path | None = None,
    device: str = "auto",
    seg_config: SegmentationConfig | None = None,
    ball_tracker: BallTracker | None = None,
    force: bool = False,
) -> SessionMetadata:
    """Run Tier 1 indexing once per video and cache outputs in Parquet + DuckDB."""
    path = Path(video_path).resolve()
    sid = session_id or _sanitize_session_id(path.stem)
    store = SessionStore(data_dir or Path("data/sessions"))

    if store.exists(sid) and not force:
        return store.load_meta(sid)

    meta = probe_video(path)
    rallies = segment_rallies(path, meta, config=seg_config)
    poses_df = extract_poses_for_rallies(
        path,
        meta,
        rallies,
        session_id=sid,
        pose_model=pose_model,
        sample_fps=pose_fps,
        imgsz=imgsz,
        tracker=tracker,
        models_dir=models_dir,
        device=device,
    )

    tracker = ball_tracker or NullBallTracker()
    ball_records = []
    for rally in rallies:
        detections = tracker.track_segment(path, rally.start_sec, rally.end_sec, sample_fps=pose_fps)
        ball_records.extend(det.model_dump() for det in detections)
    ball_df = pd.DataFrame(ball_records) if ball_records else empty_ball_df()

    rallies_df = _build_rallies_df(rallies, poses_df)
    session_meta = SessionMetadata(
        session_id=sid,
        video_path=str(path),
        width=meta.width,
        height=meta.height,
        fps=meta.fps,
        frame_count=meta.frame_count,
        duration_sec=meta.duration_sec,
        pose_model=pose_model,
        sample_fps=pose_fps,
        indexed_at=datetime.now(UTC).isoformat(),
        num_rallies=len(rallies),
        num_pose_rows=len(poses_df),
    )
    store.save_session(session_meta, rallies_df, poses_df, ball_df)
    return session_meta
