"""Deterministic pose kinematics computed from cached COCO-17 keypoints."""

from __future__ import annotations

import numpy as np
import pandas as pd

from tennis_vision.schemas import KinematicsSummary, MetricStats
from tennis_vision.store import SessionStore


def angle_deg(
    a: tuple[float, float] | np.ndarray,
    b: tuple[float, float] | np.ndarray,
    c: tuple[float, float] | np.ndarray,
) -> float | None:
    """Compute interior angle ABC (at vertex b) in degrees within [0, 180]."""
    pa = np.asarray(a, dtype=np.float64)
    pb = np.asarray(b, dtype=np.float64)
    pc = np.asarray(c, dtype=np.float64)
    if np.any(~np.isfinite(pa)) or np.any(~np.isfinite(pb)) or np.any(~np.isfinite(pc)):
        return None
    v1 = pa - pb
    v2 = pc - pb
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 < 1e-6 or n2 < 1e-6:
        return None
    cos_theta = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
    return float(np.degrees(np.arccos(cos_theta)))


def _kp_point(row: pd.Series, name: str, min_conf: float) -> tuple[float, float] | None:
    conf = row.get(f"kp_{name}_conf", np.nan)
    x = row.get(f"kp_{name}_x", np.nan)
    y = row.get(f"kp_{name}_y", np.nan)
    if not (np.isfinite(conf) and np.isfinite(x) and np.isfinite(y)):
        return None
    if float(conf) < min_conf:
        return None
    return (float(x), float(y))


def _joint_angle(
    row: pd.Series,
    a_name: str,
    b_name: str,
    c_name: str,
    min_conf: float,
) -> float:
    pa = _kp_point(row, a_name, min_conf)
    pb = _kp_point(row, b_name, min_conf)
    pc = _kp_point(row, c_name, min_conf)
    if pa is None or pb is None or pc is None:
        return float("nan")
    val = angle_deg(pa, pb, pc)
    return float("nan") if val is None else val


def _midpoint(
    p1: tuple[float, float] | None,
    p2: tuple[float, float] | None,
) -> tuple[float, float] | None:
    if p1 is not None and p2 is not None:
        return ((p1[0] + p2[0]) * 0.5, (p1[1] + p2[1]) * 0.5)
    return p1 or p2


def compute_frame_kinematics(poses_df: pd.DataFrame, min_conf: float = 0.3) -> pd.DataFrame:
    """Compute per-frame joint angles and normalized body heights from pose rows."""
    cols = [
        "frame_idx",
        "timestamp_sec",
        "left_knee_deg",
        "right_knee_deg",
        "left_elbow_deg",
        "right_elbow_deg",
        "left_shoulder_deg",
        "right_shoulder_deg",
        "torso_lean_deg",
        "hip_height_norm",
        "wrist_peak_height_norm",
    ]
    if poses_df.empty:
        return pd.DataFrame(columns=cols)

    records: list[dict[str, float | int]] = []
    for _, row in poses_df.iterrows():
        l_shoulder = _kp_point(row, "left_shoulder", min_conf)
        r_shoulder = _kp_point(row, "right_shoulder", min_conf)
        l_hip = _kp_point(row, "left_hip", min_conf)
        r_hip = _kp_point(row, "right_hip", min_conf)
        l_wrist = _kp_point(row, "left_wrist", min_conf)
        r_wrist = _kp_point(row, "right_wrist", min_conf)

        shoulder_mid = _midpoint(l_shoulder, r_shoulder)
        hip_mid = _midpoint(l_hip, r_hip)

        torso_lean = float("nan")
        if shoulder_mid is not None and hip_mid is not None:
            vec = (shoulder_mid[0] - hip_mid[0], shoulder_mid[1] - hip_mid[1])
            norm = float(np.hypot(vec[0], vec[1]))
            if norm > 1e-6:
                # Angle against vertical up vector (0, -1) in image coordinates
                cos_up = float(np.clip(-vec[1] / norm, -1.0, 1.0))
                torso_lean = float(np.degrees(np.arccos(cos_up)))

        bbox_y1 = float(row.get("bbox_y1", np.nan))
        bbox_y2 = float(row.get("bbox_y2", np.nan))
        bbox_h = bbox_y2 - bbox_y1 if np.isfinite(bbox_y1) and np.isfinite(bbox_y2) else float("nan")

        hip_h_norm = float("nan")
        if hip_mid is not None and np.isfinite(bbox_h) and bbox_h > 1e-6:
            hip_h_norm = (bbox_y2 - hip_mid[1]) / bbox_h

        valid_wrist_ys = [p[1] for p in (l_wrist, r_wrist) if p is not None]
        wrist_h_norm = float("nan")
        if valid_wrist_ys and np.isfinite(bbox_h) and bbox_h > 1e-6:
            wrist_h_norm = (bbox_y2 - min(valid_wrist_ys)) / bbox_h

        records.append(
            {
                "frame_idx": int(row["frame_idx"]),
                "timestamp_sec": float(row["timestamp_sec"]),
                "left_knee_deg": _joint_angle(row, "left_hip", "left_knee", "left_ankle", min_conf),
                "right_knee_deg": _joint_angle(
                    row, "right_hip", "right_knee", "right_ankle", min_conf
                ),
                "left_elbow_deg": _joint_angle(
                    row, "left_shoulder", "left_elbow", "left_wrist", min_conf
                ),
                "right_elbow_deg": _joint_angle(
                    row, "right_shoulder", "right_elbow", "right_wrist", min_conf
                ),
                "left_shoulder_deg": _joint_angle(
                    row, "left_hip", "left_shoulder", "left_elbow", min_conf
                ),
                "right_shoulder_deg": _joint_angle(
                    row, "right_hip", "right_shoulder", "right_elbow", min_conf
                ),
                "torso_lean_deg": torso_lean,
                "hip_height_norm": hip_h_norm,
                "wrist_peak_height_norm": wrist_h_norm,
            }
        )
    return pd.DataFrame(records, columns=cols)


def _metric_stats(series: pd.Series) -> MetricStats:
    valid = series.dropna().astype(float)
    if valid.empty:
        return MetricStats(mean=None, min=None, max=None, std=None, count=0)
    return MetricStats(
        mean=round(float(valid.mean()), 2),
        min=round(float(valid.min()), 2),
        max=round(float(valid.max()), 2),
        std=round(float(valid.std(ddof=0)), 2),
        count=len(valid),
    )


def compute_pose_kinematics(
    store: SessionStore,
    session_id: str,
    start_sec: float,
    end_sec: float,
    player: str = "near",
    min_conf: float = 0.3,
) -> tuple[KinematicsSummary, pd.DataFrame]:
    """Query DuckDB poses for a segment and compute summary + per-frame kinematics."""
    poses_df = store.query_poses(session_id, start_sec, end_sec, player=player)
    frame_df = compute_frame_kinematics(poses_df, min_conf=min_conf)

    summary = KinematicsSummary(
        session_id=session_id,
        player=player,
        start_sec=round(float(start_sec), 3),
        end_sec=round(float(end_sec), 3),
        num_frames=len(frame_df),
        left_knee_deg=_metric_stats(frame_df["left_knee_deg"]),
        right_knee_deg=_metric_stats(frame_df["right_knee_deg"]),
        left_elbow_deg=_metric_stats(frame_df["left_elbow_deg"]),
        right_elbow_deg=_metric_stats(frame_df["right_elbow_deg"]),
        left_shoulder_deg=_metric_stats(frame_df["left_shoulder_deg"]),
        right_shoulder_deg=_metric_stats(frame_df["right_shoulder_deg"]),
        torso_lean_deg=_metric_stats(frame_df["torso_lean_deg"]),
        hip_height_norm=_metric_stats(frame_df["hip_height_norm"]),
        wrist_peak_height_norm=_metric_stats(frame_df["wrist_peak_height_norm"]),
    )
    return summary, frame_df
