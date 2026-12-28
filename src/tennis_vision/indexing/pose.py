"""Ultralytics YOLO26-pose tracking and COCO-17 keypoint extraction."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from tennis_vision.config import resolve_pose_model
from tennis_vision.indexing.video import iter_sampled_frames
from tennis_vision.schemas import COCO_KEYPOINTS, RallySegment, VideoMetadata

logger = logging.getLogger(__name__)


def pose_columns() -> list[str]:
    """Return canonical column order for the poses DataFrame/Parquet table."""
    cols = [
        "session_id",
        "rally_id",
        "frame_idx",
        "timestamp_sec",
        "track_id",
        "player_role",
        "det_conf",
        "bbox_x1",
        "bbox_y1",
        "bbox_x2",
        "bbox_y2",
        "court_x_norm",
        "court_y_norm",
        "bbox_h_norm",
    ]
    for name in COCO_KEYPOINTS:
        cols.extend([f"kp_{name}_x", f"kp_{name}_y", f"kp_{name}_conf"])
    return cols


def empty_poses_df() -> pd.DataFrame:
    """Return an empty poses DataFrame with the canonical typed schema."""
    data: dict[str, pd.Series] = {}
    int_cols = {"rally_id", "frame_idx", "track_id"}
    str_cols = {"session_id", "player_role"}
    for col in pose_columns():
        if col in int_cols:
            data[col] = pd.Series(dtype="int64")
        elif col in str_cols:
            data[col] = pd.Series(dtype="string")
        else:
            data[col] = pd.Series(dtype="float64")
    return pd.DataFrame(data)


def resolve_device(device: str = "auto") -> str:
    """Resolve inference device ('mps' on Apple Silicon when available, else 'cpu')."""
    if device != "auto":
        return device
    import torch

    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def assign_player_roles(df: pd.DataFrame) -> pd.DataFrame:
    """Assign 'near', 'far', or 'other' player_role per track_id."""
    if df.empty:
        out = df.copy()
        if "player_role" not in out.columns:
            out["player_role"] = pd.Series(dtype="string")
        return out

    out = df.copy()
    has_knees = "kp_left_knee_conf" in out.columns and "kp_right_knee_conf" in out.columns
    if has_knees:
        out["_leg_vis"] = (
            (out["kp_left_knee_conf"] >= 0.3) | (out["kp_right_knee_conf"] >= 0.3)
        ).astype(float)
        any_legs_visible = bool(out["_leg_vis"].any())
    else:
        out["_leg_vis"] = 1.0
        any_legs_visible = False

    stats = out.groupby("track_id", as_index=False).agg(
        n_frames=("frame_idx", "nunique"),
        median_y2=("court_y_norm", "median"),
        median_h=("bbox_h_norm", "median"),
        std_x=("court_x_norm", lambda s: float(np.nanstd(s.to_numpy(dtype=float)))),
        std_y=("court_y_norm", lambda s: float(np.nanstd(s.to_numpy(dtype=float)))),
        leg_vis=("_leg_vis", "mean"),
    )
    out = out.drop(columns=["_leg_vis"])
    stats["pos_std"] = stats["std_x"].fillna(0.0) + stats["std_y"].fillna(0.0)
    stats["motion_factor"] = 0.25 + stats["pos_std"]
    stats["body_factor"] = (0.1 + stats["leg_vis"]) if any_legs_visible else 1.0
    stats["score"] = (
        stats["n_frames"] * stats["median_h"] * stats["motion_factor"] * stats["body_factor"]
    )

    max_frames = int(stats["n_frames"].max())
    if len(stats) > 1:
        min_keep = max(2, int(0.05 * max_frames))
        prominent = stats[stats["n_frames"] >= min_keep].copy()
        if prominent.empty:
            prominent = stats.copy()
    else:
        prominent = stats.copy()

    prominent = prominent.sort_values("score", ascending=False)
    role_map: dict[int, str] = {int(tid): "other" for tid in stats["track_id"].tolist()}

    if len(prominent) == 1:
        role_map[int(prominent.iloc[0]["track_id"])] = "near"
    elif len(prominent) >= 2:
        top2 = prominent.iloc[:2].sort_values("median_y2", ascending=False)
        role_map[int(top2.iloc[0]["track_id"])] = "near"
        role_map[int(top2.iloc[1]["track_id"])] = "far"

    out["player_role"] = out["track_id"].map(role_map).fillna("other").astype(str)
    return out


def _flatten_result(
    result: Any,
    *,
    session_id: str,
    rally_id: int,
    frame_idx: int,
    timestamp_sec: float,
    img_w: int,
    img_h: int,
    track_offset: int,
) -> tuple[list[dict[str, Any]], int]:
    """Flatten one Ultralytics Results object into pose table rows."""
    boxes = getattr(result, "boxes", None)
    keypoints = getattr(result, "keypoints", None)
    if boxes is None or keypoints is None or len(boxes) == 0:
        return [], track_offset

    xyxy = boxes.xyxy.cpu().numpy()
    det_confs = boxes.conf.cpu().numpy() if boxes.conf is not None else np.ones(len(xyxy))
    raw_ids = boxes.id.cpu().numpy().astype(int) if boxes.id is not None else None
    kp_xy = keypoints.xy.cpu().numpy()
    kp_conf = (
        keypoints.conf.cpu().numpy()
        if keypoints.conf is not None
        else np.ones(kp_xy.shape[:2], dtype=np.float64)
    )

    rows: list[dict[str, Any]] = []
    max_raw_id = -1
    for i in range(len(xyxy)):
        x1, y1, x2, y2 = (float(v) for v in xyxy[i])
        if raw_ids is not None:
            raw_tid = int(raw_ids[i])
            max_raw_id = max(max_raw_id, raw_tid)
            tid = track_offset + raw_tid
        else:
            tid = track_offset + i
            max_raw_id = max(max_raw_id, i)

        bbox_h = max(0.0, y2 - y1)
        row: dict[str, Any] = {
            "session_id": session_id,
            "rally_id": int(rally_id),
            "frame_idx": int(frame_idx),
            "timestamp_sec": round(float(timestamp_sec), 4),
            "track_id": int(tid),
            "player_role": "other",
            "det_conf": float(det_confs[i]),
            "bbox_x1": x1,
            "bbox_y1": y1,
            "bbox_x2": x2,
            "bbox_y2": y2,
            "court_x_norm": ((x1 + x2) * 0.5) / img_w if img_w > 0 else np.nan,
            "court_y_norm": y2 / img_h if img_h > 0 else np.nan,
            "bbox_h_norm": bbox_h / img_h if img_h > 0 else np.nan,
        }
        for kp_idx, kp_name in enumerate(COCO_KEYPOINTS):
            row[f"kp_{kp_name}_x"] = float(kp_xy[i, kp_idx, 0])
            row[f"kp_{kp_name}_y"] = float(kp_xy[i, kp_idx, 1])
            row[f"kp_{kp_name}_conf"] = float(kp_conf[i, kp_idx])
        rows.append(row)

    next_offset = track_offset + max_raw_id + 1 if max_raw_id >= 0 else track_offset
    return rows, next_offset


def _reset_tracker(model: Any) -> None:
    if getattr(model, "predictor", None) is not None:
        model.predictor = None


def extract_poses_for_rallies(
    video_path: Path,
    meta: VideoMetadata,
    rallies: list[RallySegment],
    *,
    session_id: str,
    pose_model: str = "yolo26s-pose.pt",
    sample_fps: float = 10.0,
    conf: float = 0.25,
    imgsz: int = 960,
    tracker: str = "botsort.yaml",
    models_dir: Path | None = None,
    device: str = "auto",
) -> pd.DataFrame:
    """Run YOLO26-pose + tracker across all rally segments and return typed DataFrame."""
    if not rallies:
        return empty_poses_df()

    from ultralytics import YOLO

    chosen_device = resolve_device(device)
    weights_path = resolve_pose_model(pose_model, models_dir)
    model = YOLO(weights_path)
    all_rows: list[dict[str, Any]] = []
    track_offset = 0
    fell_back_to_cpu = False

    for rally in rallies:
        _reset_tracker(model)
        rally_max_offset = track_offset
        for frame_idx, ts, frame_bgr in iter_sampled_frames(
            video_path,
            sample_fps=sample_fps,
            start_sec=rally.start_sec,
            end_sec=rally.end_sec,
            meta=meta,
        ):
            try:
                results = model.track(
                    frame_bgr,
                    persist=True,
                    tracker=tracker,
                    conf=conf,
                    imgsz=imgsz,
                    device=chosen_device,
                    verbose=False,
                )
            except RuntimeError as exc:
                if chosen_device == "mps" and not fell_back_to_cpu:
                    logger.warning("MPS tracking failed (%s); falling back to CPU.", exc)
                    chosen_device = "cpu"
                    fell_back_to_cpu = True
                    model = YOLO(weights_path)
                    results = model.track(
                        frame_bgr,
                        persist=True,
                        tracker=tracker,
                        conf=conf,
                        imgsz=imgsz,
                        device=chosen_device,
                        verbose=False,
                    )
                else:
                    raise

            if not results:
                continue
            rows, next_offset = _flatten_result(
                results[0],
                session_id=session_id,
                rally_id=rally.rally_id,
                frame_idx=frame_idx,
                timestamp_sec=ts,
                img_w=meta.width,
                img_h=meta.height,
                track_offset=track_offset,
            )
            all_rows.extend(rows)
            rally_max_offset = max(rally_max_offset, next_offset)

        track_offset = rally_max_offset

    if not all_rows:
        return empty_poses_df()

    df = pd.DataFrame(all_rows)
    df = assign_player_roles(df)
    return df[pose_columns()].sort_values(["frame_idx", "track_id"]).reset_index(drop=True)
