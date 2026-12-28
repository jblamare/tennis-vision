"""Unit tests for compare_segments and sandboxed run_python tools."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from tennis_vision.indexing.pose import assign_player_roles, empty_poses_df
from tennis_vision.schemas import SessionMetadata
from tennis_vision.store import SessionStore
from tennis_vision.tools.compare import compare_segments
from tennis_vision.tools.sandbox import run_python


def _seed_store(tmp_path: Path) -> SessionStore:
    store = SessionStore(data_dir=tmp_path / "sessions")
    meta = SessionMetadata(
        session_id="cmp_demo",
        video_path="/tmp/cmp_demo.mp4",
        width=640,
        height=480,
        fps=30.0,
        frame_count=180,
        duration_sec=6.0,
        pose_model="yolo26s-pose.pt",
        sample_fps=10.0,
        indexed_at="2026-12-28T00:00:00+00:00",
        num_rallies=1,
        num_pose_rows=6,
    )
    rallies_df = pd.DataFrame(
        [
            {
                "rally_id": 1,
                "start_sec": 0.0,
                "end_sec": 6.0,
                "duration_sec": 6.0,
                "start_frame": 0,
                "end_frame": 180,
                "mean_motion": 0.05,
                "peak_motion": 0.12,
                "near_mean_x": 0.5,
                "near_mean_y": 0.85,
                "far_mean_x": float("nan"),
                "far_mean_y": float("nan"),
                "num_pose_frames": 6,
            }
        ]
    )

    rows = []
    # Group A (0..2s): straighter knee (~180 deg)
    # Group B (3..5s): bent knee (~90 deg)
    for idx, ts in enumerate((0.5, 1.0, 1.5, 3.5, 4.0, 4.5)):
        row = {col: 0.0 for col in empty_poses_df().columns}
        is_bent = ts >= 3.0
        row.update(
            {
                "session_id": "cmp_demo",
                "rally_id": 1,
                "frame_idx": idx * 10,
                "timestamp_sec": ts,
                "track_id": 1,
                "player_role": "near",
                "det_conf": 0.9,
                "bbox_x1": 100.0,
                "bbox_y1": 100.0,
                "bbox_x2": 200.0,
                "bbox_y2": 300.0,
                "court_x_norm": 0.5,
                "court_y_norm": 0.85,
                "bbox_h_norm": 0.45,
                "kp_left_hip_x": 140.0,
                "kp_left_hip_y": 200.0,
                "kp_left_hip_conf": 0.9,
                "kp_left_knee_x": 140.0,
                "kp_left_knee_y": 250.0,
                "kp_left_knee_conf": 0.9,
                "kp_left_ankle_x": 190.0 if is_bent else 140.0,
                "kp_left_ankle_y": 250.0 if is_bent else 300.0,
                "kp_left_ankle_conf": 0.9,
            }
        )
        rows.append(row)

    store.save_session(meta, rallies_df, assign_player_roles(pd.DataFrame(rows)))
    return store


def test_compare_segments_computes_delta_and_saves_plot(tmp_path: Path) -> None:
    store = _seed_store(tmp_path)
    out_dir = tmp_path / "outputs"
    res = compare_segments(
        store,
        "cmp_demo",
        group_a=[(0.0, 2.0)],
        group_b=[(3.0, 5.0)],
        metrics=["left_knee_deg"],
        label_a="Early",
        label_b="Late",
        save_plot=True,
        outputs_dir=out_dir,
    )
    stats = res["metrics"]["left_knee_deg"]
    assert stats["mean_a"] == pytest.approx(180.0, abs=1e-3)
    assert stats["mean_b"] == pytest.approx(90.0, abs=1e-3)
    assert stats["delta_b_minus_a"] == pytest.approx(-90.0, abs=1e-3)
    assert "plot_path" in res
    assert Path(res["plot_path"]).exists()


def test_run_python_read_only_chart_and_blocks(tmp_path: Path) -> None:
    store = _seed_store(tmp_path)
    out_dir = tmp_path / "outputs"

    ok_res = run_python(
        store,
        "cmp_demo",
        """
df = conn.execute("SELECT COUNT(*) AS n FROM poses").fetchdf()
print("rows=", int(df.loc[0, "n"]))
plt.figure(figsize=(4, 3))
plt.plot([0, 1], [1, 2])
save_chart("tiny_plot.png")
""",
        outputs_dir=out_dir,
    )
    assert ok_res["ok"] is True
    assert "rows= 6" in ok_res["stdout"]
    assert len(ok_res["saved_charts"]) == 1
    assert Path(ok_res["saved_charts"][0]).exists()

    blocked = run_python(store, "cmp_demo", "import subprocess\nprint('no')", outputs_dir=out_dir)
    assert blocked["ok"] is False
    assert "forbidden" in blocked["stderr"].lower()

    write_attempt = run_python(
        store,
        "cmp_demo",
        "conn.execute('DROP TABLE poses')",
        outputs_dir=out_dir,
    )
    assert write_attempt["ok"] is False
