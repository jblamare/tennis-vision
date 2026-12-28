"""Typer + Rich CLI for tennis-vision (Tier 1 indexing + Step 2 active-vision agent)."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.markdown import Markdown
from rich.table import Table

from tennis_vision.agent import run_investigator
from tennis_vision.agent.llm import create_llm_clients
from tennis_vision.config import get_settings
from tennis_vision.indexing.pipeline import index_video
from tennis_vision.store import SessionStore
from tennis_vision.tools.kinematics import compute_pose_kinematics
from tennis_vision.tools.visuals import sample_player_strip

app = typer.Typer(
    name="tennis-vision",
    help="Local-first tennis video pre-indexer and active-vision CV investigator.",
    no_args_is_help=True,
)
console = Console()


@app.command("index")
def index_cmd(
    video: Annotated[Path, typer.Argument(help="Path to input tennis video file.")],
    session_id: str | None = typer.Option(None, "--session-id", help="Session identifier."),
    pose_model: str | None = typer.Option(None, "--pose-model", help="Ultralytics pose weights."),
    pose_fps: float = typer.Option(10.0, "--pose-fps", help="FPS for pose extraction."),
    imgsz: int | None = typer.Option(None, "--imgsz", help="Inference image size."),
    tracker: str | None = typer.Option(None, "--tracker", help="Tracker yaml (botsort/bytetrack)."),
    device: str = typer.Option("auto", "--device", help="Device: auto, mps, cpu."),
    force: bool = typer.Option(False, "--force", help="Re-index even if cache exists."),
) -> None:
    """Run Tier 1 indexing (rally segmentation + YOLO26-pose) and cache locally."""
    settings = get_settings()
    meta = index_video(
        video,
        session_id=session_id,
        data_dir=settings.data_dir,
        pose_model=pose_model or settings.pose_model,
        pose_fps=pose_fps,
        imgsz=imgsz if imgsz is not None else settings.pose_imgsz,
        tracker=tracker or settings.pose_tracker,
        models_dir=settings.models_dir,
        device=device,
        force=force,
    )
    store = SessionStore(settings.data_dir)
    console.print(f"[bold green]Indexed session:[/bold green] {meta.session_id}")
    console.print(
        f"Video: {meta.width}x{meta.height} @ {meta.fps:.2f} fps ({meta.duration_sec:.2f}s)"
    )
    console.print(
        f"Rallies: {meta.num_rallies} | Pose rows: {meta.num_pose_rows} | "
        f"Model: {meta.pose_model}"
    )
    console.print(f"Cache: {store.session_dir(meta.session_id)}")


@app.command("rallies")
def rallies_cmd(
    session_id: str = typer.Argument(..., help="Cached session identifier."),
) -> None:
    """Display detected rallies queried from the session DuckDB database."""
    settings = get_settings()
    store = SessionStore(settings.data_dir)
    rallies = store.list_rallies(session_id)

    table = Table(title=f"Rallies — {session_id}")
    table.add_column("ID", justify="right")
    table.add_column("Start (s)", justify="right")
    table.add_column("End (s)", justify="right")
    table.add_column("Duration (s)", justify="right")
    table.add_column("Pose Frames", justify="right")
    table.add_column("Near (x, y)", justify="right")
    table.add_column("Far (x, y)", justify="right")

    for r in rallies:
        near_str = (
            f"({r['near_mean_x']:.2f}, {r['near_mean_y']:.2f})"
            if r["near_mean_x"] == r["near_mean_x"]
            else "-"
        )
        far_str = (
            f"({r['far_mean_x']:.2f}, {r['far_mean_y']:.2f})"
            if r["far_mean_x"] == r["far_mean_x"]
            else "-"
        )
        table.add_row(
            str(r["rally_id"]),
            f"{r['start_sec']:.2f}",
            f"{r['end_sec']:.2f}",
            f"{r['duration_sec']:.2f}",
            str(r["num_pose_frames"]),
            near_str,
            far_str,
        )
    console.print(table)


@app.command("smoke")
def smoke_cmd(
    video: Annotated[Path, typer.Argument(help="Path to sample tennis video file.")],
    session_id: str | None = typer.Option(None, "--session-id", help="Session identifier."),
    player: str = typer.Option("near", "--player", help="Player role or track selector."),
    num_frames: int = typer.Option(8, "--num-frames", help="Tiles in the contact sheet."),
    pose_model: str | None = typer.Option(None, "--pose-model", help="Ultralytics pose weights."),
    pose_fps: float = typer.Option(10.0, "--pose-fps", help="FPS for pose extraction."),
    imgsz: int | None = typer.Option(None, "--imgsz", help="Inference image size."),
    tracker: str | None = typer.Option(None, "--tracker", help="Tracker yaml (botsort/bytetrack)."),
    device: str = typer.Option("auto", "--device", help="Device: auto, mps, cpu."),
    force: bool = typer.Option(False, "--force", help="Re-index even if cache exists."),
) -> None:
    """Run Tier 1 smoke workflow: index -> query DuckDB -> kinematics -> contact sheet PNG."""
    settings = get_settings()
    meta = index_video(
        video,
        session_id=session_id,
        data_dir=settings.data_dir,
        pose_model=pose_model or settings.pose_model,
        pose_fps=pose_fps,
        imgsz=imgsz if imgsz is not None else settings.pose_imgsz,
        tracker=tracker or settings.pose_tracker,
        models_dir=settings.models_dir,
        device=device,
        force=force,
    )
    store = SessionStore(settings.data_dir)
    rallies = store.list_rallies(meta.session_id)
    if not rallies:
        raise typer.Exit(code=1)

    rally = rallies[0]
    summary, _ = compute_pose_kinematics(
        store,
        meta.session_id,
        start_sec=float(rally["start_sec"]),
        end_sec=float(rally["end_sec"]),
        player=player,
    )

    out_path = settings.outputs_dir / f"{meta.session_id}_rally{rally['rally_id']}_strip.png"
    sample_player_strip(
        store,
        meta.session_id,
        start_sec=float(rally["start_sec"]),
        end_sec=float(rally["end_sec"]),
        num_frames=num_frames,
        crop_player=player,
        output_path=out_path,
        max_width=settings.max_strip_width,
    )

    console.print(f"[bold green]Smoke test complete:[/bold green] {meta.session_id}")
    console.print(
        f"Rally {rally['rally_id']}: {rally['start_sec']:.2f}s - {rally['end_sec']:.2f}s "
        f"({rally['duration_sec']:.2f}s), {summary.num_frames} pose frames for '{player}'"
    )

    ktable = Table(title=f"Kinematics — {meta.session_id} (Rally {rally['rally_id']}, {player})")
    ktable.add_column("Metric")
    ktable.add_column("Mean", justify="right")
    ktable.add_column("Min", justify="right")
    ktable.add_column("Max", justify="right")
    ktable.add_column("Count", justify="right")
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
        fmt = (lambda v: f"{v:.2f}") if stat.count > 0 else (lambda _v: "-")
        ktable.add_row(
            field_name,
            fmt(stat.mean) if stat.mean is not None else "-",
            fmt(stat.min) if stat.min is not None else "-",
            fmt(stat.max) if stat.max is not None else "-",
            str(stat.count),
        )
    console.print(ktable)
    console.print(f"Contact sheet saved to: {out_path}")


@app.command("ask")
def ask_cmd(
    session_id: Annotated[str, typer.Argument(help="Cached session ID (or ID to create with --video).")],
    question: Annotated[str, typer.Argument(help="Open-ended biomechanical or tactical question.")],
    video: Annotated[
        Path | None,
        typer.Option("--video", help="Optional video path to auto-index if session is missing."),
    ] = None,
    max_iterations: int | None = typer.Option(
        None, "--max-iterations", help="Max investigation iterations."
    ),
    model: str | None = typer.Option(None, "--model", help="Planner LLM model override."),
    vlm_model: str | None = typer.Option(None, "--vlm-model", help="VLM model override."),
) -> None:
    """Run the active-vision investigator agent against a cached (or --video) session."""
    settings = get_settings()
    store = SessionStore(settings.data_dir)
    if not store.exists(session_id):
        if video is None:
            console.print(
                f"[red]Session '{session_id}' not found. Pass --video to index it first.[/red]"
            )
            raise typer.Exit(code=1)
        index_video(
            video,
            session_id=session_id,
            data_dir=settings.data_dir,
            pose_model=settings.pose_model,
            imgsz=settings.pose_imgsz,
            tracker=settings.pose_tracker,
            models_dir=settings.models_dir,
        )

    planner_client, visual_client = create_llm_clients(
        settings, planner_model=model, vlm_model=vlm_model
    )
    result = run_investigator(
        session_id,
        question,
        store=store,
        planner_client=planner_client,
        vlm_client=visual_client,
        outputs_dir=settings.outputs_dir,
        traces_dir=settings.traces_dir,
        max_iterations=max_iterations if max_iterations is not None else settings.max_iterations,
        max_strip_width=settings.max_strip_width,
        on_progress=lambda msg: console.print(msg, style="dim", markup=False),
    )

    step_table = Table(title=f"Investigation Trace — {session_id}")
    step_table.add_column("#", justify="right")
    step_table.add_column("Tool")
    step_table.add_column("Hypothesis", max_width=44)
    step_table.add_column("Verdict")
    step_table.add_column("Action")
    step_table.add_column("Tokens", justify="right")
    for s in result.steps:
        step_table.add_row(
            str(s.iteration),
            s.tool_name,
            s.hypothesis,
            s.verdict,
            s.action,
            str(s.tokens_used),
        )
    console.print(step_table)
    console.print()
    console.print(Markdown(result.answer))
    console.print()
    if result.saved_images:
        console.print(f"[bold cyan]Saved images:[/bold cyan] {', '.join(result.saved_images)}")
    console.print(
        f"[dim]Tokens: prompt={result.total_tokens.prompt_tokens}, "
        f"output={result.total_tokens.output_tokens}, "
        f"total={result.total_tokens.total_tokens}[/dim]"
    )
    console.print(f"[dim]Trace JSONL: {result.trace_path}[/dim]")
