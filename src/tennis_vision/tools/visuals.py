"""Player-centered contact-sheet PNG exporter for visual inspection."""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from tennis_vision.indexing.video import extract_frames_at_timestamps
from tennis_vision.schemas import COCO_KEYPOINTS, COCO_SKELETON
from tennis_vision.store import SessionStore
from tennis_vision.tools.kinematics import compute_frame_kinematics


def _compute_crop_box(
    pose_row: pd.Series | None,
    img_w: int,
    img_h: int,
    target_aspect: float,
) -> tuple[int, int, int, int]:
    """Compute a padded crop box around the player bbox matched to target aspect ratio."""
    if pose_row is None:
        return 0, 0, img_w, img_h

    x1 = float(pose_row["bbox_x1"])
    y1 = float(pose_row["bbox_y1"])
    x2 = float(pose_row["bbox_x2"])
    y2 = float(pose_row["bbox_y2"])
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)

    # Generous headroom keeps serve toss & racket head visible
    cx1 = x1 - 0.40 * bw
    cx2 = x2 + 0.40 * bw
    cy1 = y1 - 0.45 * bh
    cy2 = y2 + 0.15 * bh

    cw = cx2 - cx1
    ch = cy2 - cy1
    cx = (cx1 + cx2) * 0.5
    cy = (cy1 + cy2) * 0.5

    if cw / ch < target_aspect:
        cw = ch * target_aspect
    else:
        ch = cw / target_aspect

    # Clamp dimensions to image bounds while preserving aspect ratio when possible
    if cw > img_w:
        cw = float(img_w)
        ch = min(float(img_h), cw / target_aspect)
    if ch > img_h:
        ch = float(img_h)
        cw = min(float(img_w), ch * target_aspect)

    x_start = round(max(0.0, min(img_w - cw, cx - cw * 0.5)))
    y_start = round(max(0.0, min(img_h - ch, cy - ch * 0.5)))
    x_end = round(min(img_w, x_start + cw))
    y_end = round(min(img_h, y_start + ch))
    return x_start, y_start, max(x_start + 1, x_end), max(y_start + 1, y_end)


def _draw_skeleton(
    tile: np.ndarray,
    pose_row: pd.Series,
    crop_box: tuple[int, int, int, int],
    min_conf: float = 0.3,
) -> None:
    x0, y0, x1, y1 = crop_box
    cw = max(1, x1 - x0)
    ch = max(1, y1 - y0)
    th, tw = tile.shape[:2]
    sx = tw / float(cw)
    sy = th / float(ch)

    pts: list[tuple[int, int] | None] = []
    for name in COCO_KEYPOINTS:
        conf = pose_row.get(f"kp_{name}_conf", np.nan)
        x = pose_row.get(f"kp_{name}_x", np.nan)
        y = pose_row.get(f"kp_{name}_y", np.nan)
        if np.isfinite(conf) and np.isfinite(x) and np.isfinite(y) and float(conf) >= min_conf:
            px = round((float(x) - x0) * sx)
            py = round((float(y) - y0) * sy)
            pts.append((px, py))
        else:
            pts.append(None)

    for i, j in COCO_SKELETON:
        if pts[i] is not None and pts[j] is not None:
            cv2.line(tile, pts[i], pts[j], (0, 235, 160), 2, cv2.LINE_AA)
    for pt in pts:
        if pt is not None:
            cv2.circle(tile, pt, 3, (255, 220, 40), -1, cv2.LINE_AA)


def _format_angle(val: float | None) -> str:
    if val is None or not np.isfinite(val):
        return "--"
    return f"{round(float(val))}d"


def _add_header(tile: np.ndarray, label: str) -> None:
    bar_h = 28
    overlay = tile.copy()
    cv2.rectangle(overlay, (0, 0), (tile.shape[1], bar_h), (18, 22, 28), -1)
    cv2.addWeighted(overlay, 0.78, tile, 0.22, 0, tile)
    cv2.putText(
        tile,
        label,
        (8, 19),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (240, 245, 250),
        1,
        cv2.LINE_AA,
    )


def _nearest_pose_row(
    poses_df: pd.DataFrame,
    timestamp_sec: float,
    tolerance_sec: float = 0.5,
) -> tuple[int | None, pd.Series | None]:
    if poses_df.empty:
        return None, None
    diffs = (poses_df["timestamp_sec"].astype(float) - float(timestamp_sec)).abs()
    pos = int(diffs.idxmin())
    if float(diffs.loc[pos]) > tolerance_sec:
        return None, None
    return pos, poses_df.loc[pos]


def sample_player_strip(
    store: SessionStore,
    session_id: str,
    start_sec: float,
    end_sec: float,
    num_frames: int = 8,
    crop_player: str = "near",
    output_path: Path | None = None,
    *,
    draw_skeleton: bool = True,
    max_width: int = 1600,
    tile_size: tuple[int, int] = (320, 420),
    cols: int | None = None,
) -> Path:
    """Export a player-centered contact sheet PNG with optional skeleton & angle overlays."""
    if num_frames <= 0:
        raise ValueError("num_frames must be >= 1")

    meta = store.load_meta(session_id)
    clamped_start = max(0.0, float(start_sec))
    clamped_end = min(meta.duration_sec, float(end_sec))
    clamped_end = max(clamped_end, clamped_start)

    timestamps = (
        [clamped_start]
        if num_frames == 1
        else np.linspace(clamped_start, clamped_end, num_frames).tolist()
    )
    frames = extract_frames_at_timestamps(Path(meta.video_path), timestamps)
    if not frames:
        raise RuntimeError(f"Could not extract any frames from {meta.video_path}")

    poses_df = store.query_poses(
        session_id,
        max(0.0, clamped_start - 0.5),
        min(meta.duration_sec, clamped_end + 0.5),
        player=crop_player,
    )
    kin_df = compute_frame_kinematics(poses_df) if not poses_df.empty else pd.DataFrame()
    kin_by_frame = (
        kin_df.set_index("frame_idx") if not kin_df.empty else pd.DataFrame()
    )

    tile_w, tile_h = tile_size
    target_aspect = tile_w / float(tile_h)
    tiles: list[np.ndarray] = []

    for _frame_idx, ts, frame_bgr in frames:
        img_h, img_w = frame_bgr.shape[:2]
        _pos, pose_row = _nearest_pose_row(poses_df, ts, tolerance_sec=0.5)
        crop_box = _compute_crop_box(pose_row, img_w, img_h, target_aspect)
        x0, y0, x1, y1 = crop_box
        crop = frame_bgr[y0:y1, x0:x1]
        tile = cv2.resize(crop, (tile_w, tile_h), interpolation=cv2.INTER_AREA)

        if draw_skeleton and pose_row is not None:
            _draw_skeleton(tile, pose_row, crop_box)

        label = f"t={ts:.2f}s"
        if pose_row is not None and not kin_by_frame.empty:
            pose_fidx = int(pose_row["frame_idx"])
            if pose_fidx in kin_by_frame.index:
                krow = kin_by_frame.loc[pose_fidx]
                knees = [
                    float(v)
                    for v in (krow["left_knee_deg"], krow["right_knee_deg"])
                    if np.isfinite(v)
                ]
                shoulders = [
                    float(v)
                    for v in (krow["left_shoulder_deg"], krow["right_shoulder_deg"])
                    if np.isfinite(v)
                ]
                knee_val = min(knees) if knees else None
                shoulder_val = max(shoulders) if shoulders else None
                label = f"t={ts:.2f}s  K:{_format_angle(knee_val)} S:{_format_angle(shoulder_val)}"

        _add_header(tile, label)
        tiles.append(tile)

    n_tiles = len(tiles)
    grid_cols = cols if cols is not None else (n_tiles if n_tiles <= 6 else math.ceil(n_tiles / 2))
    grid_cols = max(1, min(grid_cols, n_tiles))
    grid_rows = math.ceil(n_tiles / grid_cols)

    canvas = np.full((grid_rows * tile_h, grid_cols * tile_w, 3), 18, dtype=np.uint8)
    for idx, tile in enumerate(tiles):
        r = idx // grid_cols
        c = idx % grid_cols
        canvas[r * tile_h : (r + 1) * tile_h, c * tile_w : (c + 1) * tile_w] = tile

    if canvas.shape[1] > max_width:
        scale = max_width / float(canvas.shape[1])
        canvas = cv2.resize(
            canvas,
            (max_width, max(1, round(canvas.shape[0] * scale))),
            interpolation=cv2.INTER_AREA,
        )

    out_path = Path(output_path) if output_path is not None else Path(
        f"outputs/{session_id}_{crop_player}_strip.png"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(out_path), canvas):
        raise RuntimeError(f"Failed to write contact sheet image to {out_path}")
    return out_path
