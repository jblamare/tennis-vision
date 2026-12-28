"""Unit tests for player role assignment and SessionStore Parquet/DuckDB round-trip."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from tennis_vision.indexing.pose import assign_player_roles, empty_poses_df
from tennis_vision.schemas import SessionMetadata
from tennis_vision.store import SessionStore


def _make_pose_row(
    track_id: int,
    frame_idx: int,
    ts: float,
    court_y_norm: float,
    bbox_h_norm: float,
    det_conf: float = 0.9,
) -> dict[str, object]:
    row: dict[str, object] = {col: 0.0 for col in empty_poses_df().columns}
    row.update(
        {
            "session_id": "demo",
            "rally_id": 1,
            "frame_idx": frame_idx,
            "timestamp_sec": ts,
            "track_id": track_id,
            "player_role": "other",
            "det_conf": det_conf,
            "bbox_x1": 100.0,
            "bbox_y1": 100.0,
            "bbox_x2": 200.0,
            "bbox_y2": 300.0,
            "court_x_norm": 0.5,
            "court_y_norm": court_y_norm,
            "bbox_h_norm": bbox_h_norm,
        }
    )
    return row


def test_assign_player_roles_single_and_two_players() -> None:
    single = pd.DataFrame([_make_pose_row(7, i, i * 0.1, 0.85, 0.4) for i in range(5)])
    single_assigned = assign_player_roles(single)
    assert set(single_assigned["player_role"]) == {"near"}

    rows = (
        [_make_pose_row(1, i, i * 0.1, 0.90, 0.45) for i in range(10)]
        + [_make_pose_row(2, i, i * 0.1, 0.42, 0.22) for i in range(10)]
        + [_make_pose_row(3, i, i * 0.1, 0.50, 0.08) for i in range(10)]
        + [_make_pose_row(99, 0, 0.0, 0.95, 0.50)]  # micro-track noise
    )
    multi = assign_player_roles(pd.DataFrame(rows))
    role_by_track = multi.groupby("track_id")["player_role"].first().to_dict()
    assert role_by_track[1] == "near"
    assert role_by_track[2] == "far"
    assert role_by_track[3] == "other"


def test_session_store_roundtrip(tmp_path: Path) -> None:
    store = SessionStore(data_dir=tmp_path)
    meta = SessionMetadata(
        session_id="demo",
        video_path="/tmp/demo.mp4",
        width=1280,
        height=720,
        fps=30.0,
        frame_count=90,
        duration_sec=3.0,
        pose_model="yolo26n-pose.pt",
        sample_fps=10.0,
        indexed_at="2026-12-27T00:00:00+00:00",
        num_rallies=1,
        num_pose_rows=6,
    )
    rallies_df = pd.DataFrame(
        [
            {
                "rally_id": 1,
                "start_sec": 0.0,
                "end_sec": 3.0,
                "duration_sec": 3.0,
                "start_frame": 0,
                "end_frame": 90,
                "mean_motion": 0.04,
                "peak_motion": 0.10,
                "near_mean_x": 0.5,
                "near_mean_y": 0.88,
                "far_mean_x": 0.5,
                "far_mean_y": 0.40,
                "num_pose_frames": 3,
            }
        ]
    )
    poses_df = assign_player_roles(
        pd.DataFrame(
            [_make_pose_row(1, i, i * 0.5, 0.88, 0.45) for i in range(3)]
            + [_make_pose_row(2, i, i * 0.5, 0.40, 0.22) for i in range(3)]
        )
    )

    store.save_session(meta, rallies_df, poses_df)
    assert store.exists("demo")
    loaded = store.load_meta("demo")
    assert loaded.session_id == "demo"
    assert loaded.num_pose_rows == 6

    rallies = store.list_rallies("demo")
    assert len(rallies) == 1
    assert rallies[0]["rally_id"] == 1

    near_df = store.query_poses("demo", 0.0, 2.0, player="near")
    assert len(near_df) == 3
    assert set(near_df["track_id"]) == {1}

    far_df = store.query_poses("demo", 0.0, 2.0, player="far")
    assert len(far_df) == 3
    assert set(far_df["track_id"]) == {2}

    track_df = store.query_poses("demo", 0.0, 2.0, player="track_2")
    assert len(track_df) == 3

    sql_df = store.query_sql("demo", "SELECT COUNT(*) AS n FROM poses")
    assert int(sql_df.loc[0, "n"]) == 6


def test_assign_player_roles_demotes_seated_official() -> None:
    def _row(
        track_id: int,
        frame_idx: int,
        court_x: float,
        court_y: float,
        bbox_h: float,
        knee_conf: float,
    ) -> dict[str, object]:
        row = _make_pose_row(track_id, frame_idx, frame_idx * 0.1, court_y, bbox_h)
        row["court_x_norm"] = court_x
        row["kp_left_knee_conf"] = knee_conf
        row["kp_right_knee_conf"] = knee_conf
        return row

    rows = (
        # Stationary seated official at bottom edge with no visible knees
        [_row(3, i, 0.72, 1.00, 0.22, 0.0) for i in range(60)]
        # Moving near player with visible legs
        + [_row(5, i, 0.40 + 0.01 * i, 0.85, 0.35, 0.9) for i in range(40)]
        # Moving far player with visible legs
        + [_row(10, i, 0.60 - 0.005 * i, 0.50, 0.22, 0.9) for i in range(30)]
    )
    assigned = assign_player_roles(pd.DataFrame(rows))
    role_by_track = assigned.groupby("track_id")["player_role"].first().to_dict()
    assert role_by_track[3] == "other"
    assert role_by_track[5] == "near"
    assert role_by_track[10] == "far"
