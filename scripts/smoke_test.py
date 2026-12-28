#!/usr/bin/env python3
"""Standalone Step 1 smoke test script.

Indexes a video with Tier 1 (rally segmentation + YOLO26-pose -> Parquet/DuckDB),
queries DuckDB for the first detected rally, computes deterministic kinematics,
and exports a player-cropped contact-sheet PNG to outputs/.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from rich.console import Console
from rich.table import Table

from tennis_vision.config import get_settings
from tennis_vision.indexing.pipeline import index_video
from tennis_vision.store import SessionStore
from tennis_vision.tools.kinematics import compute_pose_kinematics
from tennis_vision.tools.visuals import sample_player_strip


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Step 1 Tier 1 CV smoke test.")
    parser.add_argument("--video", type=Path, required=True, help="Input tennis video path.")
    parser.add_argument("--session-id", type=str, default=None, help="Session ID override.")
    parser.add_argument("--player", type=str, default="near", help="Player selector (near/far).")
    parser.add_argument("--num-frames", type=int, default=8, help="Tiles in contact sheet.")
    parser.add_argument("--pose-model", type=str, default=None, help="Ultralytics pose weights.")
    parser.add_argument("--imgsz", type=int, default=None, help="Inference image size.")
    parser.add_argument("--tracker", type=str, default=None, help="Tracker yaml (botsort/bytetrack).")
    parser.add_argument("--pose-fps", type=float, default=10.0, help="Pose extraction FPS.")
    parser.add_argument("--device", type=str, default="auto", help="Device: auto, mps, cpu.")
    parser.add_argument("--force", action="store_true", help="Force re-indexing.")
    args = parser.parse_args()

    console = Console()
    settings = get_settings()

    meta = index_video(
        args.video,
        session_id=args.session_id,
        data_dir=settings.data_dir,
        pose_model=args.pose_model or settings.pose_model,
        pose_fps=args.pose_fps,
        imgsz=args.imgsz if args.imgsz is not None else settings.pose_imgsz,
        tracker=args.tracker or settings.pose_tracker,
        models_dir=settings.models_dir,
        device=args.device,
        force=args.force,
    )
    store = SessionStore(settings.data_dir)
    rallies = store.list_rallies(meta.session_id)
    if not rallies:
        console.print("[red]No rallies detected.[/red]")
        return 1

    rally = rallies[0]
    console.print(
        f"[bold green]Session:[/bold green] {meta.session_id} | "
        f"{meta.width}x{meta.height} @ {meta.fps:.2f}fps ({meta.duration_sec:.2f}s) | "
        f"rallies={meta.num_rallies} | pose_rows={meta.num_pose_rows}"
    )

    rally_table = Table(title=f"DuckDB Rallies — {meta.session_id}")
    rally_table.add_column("ID", justify="right")
    rally_table.add_column("Start", justify="right")
    rally_table.add_column("End", justify="right")
    rally_table.add_column("Duration", justify="right")
    rally_table.add_column("Pose Frames", justify="right")
    for r in rallies:
        rally_table.add_row(
            str(r["rally_id"]),
            f"{r['start_sec']:.2f}s",
            f"{r['end_sec']:.2f}s",
            f"{r['duration_sec']:.2f}s",
            str(r["num_pose_frames"]),
        )
    console.print(rally_table)

    summary, _ = compute_pose_kinematics(
        store,
        meta.session_id,
        start_sec=float(rally["start_sec"]),
        end_sec=float(rally["end_sec"]),
        player=args.player,
    )

    kin_table = Table(
        title=f"Kinematics — Rally {rally['rally_id']} ({args.player}, n={summary.num_frames})"
    )
    kin_table.add_column("Metric")
    kin_table.add_column("Mean", justify="right")
    kin_table.add_column("Min", justify="right")
    kin_table.add_column("Max", justify="right")
    kin_table.add_column("Count", justify="right")
    for field_name in (
        "left_knee_deg",
        "right_knee_deg",
        "left_elbow_deg",
        "right_elbow_deg",
        "left_shoulder_deg",
        "right_shoulder_deg",
        "torso_lean_deg",
        "hip_height_norm",
        "wrist_peak_height_norm",
    ):
        stat = getattr(summary, field_name)
        kin_table.add_row(
            field_name,
            f"{stat.mean:.2f}" if stat.mean is not None else "-",
            f"{stat.min:.2f}" if stat.min is not None else "-",
            f"{stat.max:.2f}" if stat.max is not None else "-",
            str(stat.count),
        )
    console.print(kin_table)

    out_path = settings.outputs_dir / f"{meta.session_id}_rally{rally['rally_id']}_strip.png"
    sample_player_strip(
        store,
        meta.session_id,
        start_sec=float(rally["start_sec"]),
        end_sec=float(rally["end_sec"]),
        num_frames=args.num_frames,
        crop_player=args.player,
        output_path=out_path,
    )
    console.print(f"[bold cyan]Contact sheet:[/bold cyan] {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
