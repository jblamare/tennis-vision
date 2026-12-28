"""Unit tests for deterministic pose kinematics helpers."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from tennis_vision.indexing.pose import empty_poses_df
from tennis_vision.tools.kinematics import angle_deg, compute_frame_kinematics


def test_angle_deg_geometry() -> None:
    assert angle_deg((0.0, 1.0), (0.0, 0.0), (1.0, 0.0)) == pytest.approx(90.0, abs=1e-6)
    assert angle_deg((-1.0, 0.0), (0.0, 0.0), (1.0, 0.0)) == pytest.approx(180.0, abs=1e-6)
    assert angle_deg((0.0, 1.0), (0.0, 0.0), (1.0, 1.0)) == pytest.approx(45.0, abs=1e-6)
    assert angle_deg((0.0, 0.0), (0.0, 0.0), (1.0, 0.0)) is None
    assert angle_deg((math.nan, 0.0), (0.0, 0.0), (1.0, 0.0)) is None


def test_compute_frame_kinematics_and_conf_masking() -> None:
    base = empty_poses_df()
    row = {col: 0.0 for col in base.columns}
    row.update(
        {
            "session_id": "s1",
            "rally_id": 1,
            "frame_idx": 10,
            "timestamp_sec": 1.0,
            "track_id": 1,
            "player_role": "near",
            "det_conf": 0.9,
            "bbox_x1": 100.0,
            "bbox_y1": 100.0,
            "bbox_x2": 200.0,
            "bbox_y2": 300.0,
            "court_x_norm": 0.5,
            "court_y_norm": 0.8,
            "bbox_h_norm": 0.5,
            # Vertical torso
            "kp_left_shoulder_x": 140.0,
            "kp_left_shoulder_y": 140.0,
            "kp_left_shoulder_conf": 0.9,
            "kp_right_shoulder_x": 160.0,
            "kp_right_shoulder_y": 140.0,
            "kp_right_shoulder_conf": 0.9,
            "kp_left_hip_x": 140.0,
            "kp_left_hip_y": 200.0,
            "kp_left_hip_conf": 0.9,
            "kp_right_hip_x": 160.0,
            "kp_right_hip_y": 200.0,
            "kp_right_hip_conf": 0.9,
            # Left knee: 90 deg at (140, 250)
            "kp_left_knee_x": 140.0,
            "kp_left_knee_y": 250.0,
            "kp_left_knee_conf": 0.9,
            "kp_left_ankle_x": 190.0,
            "kp_left_ankle_y": 250.0,
            "kp_left_ankle_conf": 0.9,
            # Right knee: low confidence ankle should mask to NaN
            "kp_right_knee_x": 160.0,
            "kp_right_knee_y": 250.0,
            "kp_right_knee_conf": 0.9,
            "kp_right_ankle_x": 160.0,
            "kp_right_ankle_y": 300.0,
            "kp_right_ankle_conf": 0.1,
            # Left elbow: 180 deg straight arm pointing up
            "kp_left_elbow_x": 140.0,
            "kp_left_elbow_y": 110.0,
            "kp_left_elbow_conf": 0.9,
            "kp_left_wrist_x": 140.0,
            "kp_left_wrist_y": 80.0,
            "kp_left_wrist_conf": 0.9,
            # Right wrist lower confidence
            "kp_right_elbow_x": 160.0,
            "kp_right_elbow_y": 160.0,
            "kp_right_elbow_conf": 0.9,
            "kp_right_wrist_x": 180.0,
            "kp_right_wrist_y": 160.0,
            "kp_right_wrist_conf": 0.9,
        }
    )
    poses_df = pd.DataFrame([row])
    kin = compute_frame_kinematics(poses_df, min_conf=0.3)

    assert len(kin) == 1
    assert kin.loc[0, "left_knee_deg"] == pytest.approx(90.0, abs=1e-5)
    assert np.isnan(kin.loc[0, "right_knee_deg"])
    assert kin.loc[0, "left_elbow_deg"] == pytest.approx(180.0, abs=1e-5)
    assert kin.loc[0, "left_shoulder_deg"] == pytest.approx(180.0, abs=1e-5)
    assert kin.loc[0, "torso_lean_deg"] == pytest.approx(0.0, abs=1e-5)
    assert kin.loc[0, "hip_height_norm"] == pytest.approx((300.0 - 200.0) / 200.0, abs=1e-5)
    assert kin.loc[0, "wrist_peak_height_norm"] == pytest.approx((300.0 - 80.0) / 200.0, abs=1e-5)
