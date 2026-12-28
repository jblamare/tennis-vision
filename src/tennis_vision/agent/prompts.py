"""Prompts and system instructions for the active-vision tennis investigator."""

from __future__ import annotations

import json
from typing import Any

from tennis_vision.agent.state import HypothesisPlan, StepRecord
from tennis_vision.schemas import SessionMetadata
from tennis_vision.tools.compare import VALID_METRICS

PLANNER_SYSTEM = """\
You are an expert tennis biomechanics investigator working with a local DuckDB/Parquet CV index.
Instead of summarizing raw video, you investigate open-ended questions through a bounded loop:
Observe -> Hypothesize -> Query CV -> Inspect & Pivot -> Synthesize.

Rules:
- Form ONE concrete, testable biomechanical or tactical hypothesis per step.
- Combine deterministic pose kinematics with targeted high-resolution player-cropped contact sheets.
- Use narrow windows (e.g., 1.5s–4.0s) when calling `sample_player_strip` so the player fills the strip cleanly.
- Never repeat an identical tool call that already succeeded.
- Cite only timestamps, players, and metrics grounded in the cached session data.
"""

INSPECTOR_SYSTEM = """\
You are an expert tennis coach and biomechanics reviewer inspecting deterministic CV metrics
and (when attached) player-cropped contact sheet PNGs.

Rules:
- Be strictly honest and grounded: report what the numbers and visible frames actually show.
- If images are attached, inspect posture, knee bend, toss release/height, trophy position,
  racket drop, torso lean, balance, and contact point relative to the body—put concrete details
  in `visual_observations`.
- If the hypothesis is refuted, inconclusive, or only partially supported (e.g., you have numbers
  without visual confirmation, or vice versa), set `action="pivot"` and provide a concrete `next_angle`.
- Only set `action="synthesize"` when you have strong, converging evidence (ideally both kinematic
  numbers AND visual inspection of key moments) to answer the user's question thoroughly.
"""

SYNTHESIZER_SYSTEM = """\
You are a concise, evidence-backed tennis coach writing a final critique from an active-vision
investigation. Cite exact video timestamps, measured kinematic numbers/deltas, concrete visual
observations from the contact sheets, and saved artifact paths in `outputs/`. Acknowledge 2D
camera-projection limits honestly where relevant (e.g., side/rear angle affects apparent joint angles).
"""


def _format_steps(steps: list[StepRecord]) -> str:
    if not steps:
        return "None yet."
    blocks: list[str] = []
    for s in steps:
        blocks.append(
            f"Step {s.iteration} [{s.tool_name}, ok={s.tool_ok}, verdict={s.verdict}, "
            f"action={s.action}]\n"
            f"  Hypothesis: {s.hypothesis}\n"
            f"  Args: {json.dumps(s.tool_args, default=str)}\n"
            f"  Finding: {s.key_finding}\n"
            + (f"  Visual: {s.visual_observations}\n" if s.visual_observations else "")
            + (f"  Next angle: {s.next_angle}\n" if s.next_angle else "")
            + (f"  Images: {s.saved_images}\n" if s.saved_images else "")
        )
    return "\n".join(blocks)


def build_hypothesis_prompt(
    *,
    question: str,
    meta: SessionMetadata,
    rallies: list[dict[str, Any]],
    role_summary: str,
    steps: list[StepRecord],
    iteration: int,
    max_iterations: int,
    next_angle: str | None,
) -> str:
    """Build the planner prompt for choosing the next hypothesis and CV tool call."""
    return f"""\
User question: {question}

Iteration: {iteration} / {max_iterations}
{f"Suggested next angle from previous inspection: {next_angle}" if next_angle else ""}

Session metadata:
- session_id: {meta.session_id}
- resolution: {meta.width}x{meta.height} @ {meta.fps:.2f} fps
- duration_sec: {meta.duration_sec:.2f}s
- pose_model: {meta.pose_model} (sampled at {meta.sample_fps:.1f} fps, {meta.num_pose_rows} rows)

Rallies in DuckDB:
{json.dumps(rallies, indent=2, default=str)}

Player role coverage in DuckDB:
{role_summary}

Available tools (choose exactly one `tool_name` and populate only its relevant args):
1. `list_rallies` — returns DuckDB rally table (no extra args needed).
2. `compute_pose_kinematics` — computes joint angles, torso lean, hip/wrist height stats AND
   peak/min event timestamps (deepest knee bend, peak shoulder elevation, peak wrist height).
   Args: `start_sec`, `end_sec`, `player` (default "near").
3. `sample_player_strip` — exports a player-cropped contact-sheet PNG with skeleton and K/S angles.
   Args: `start_sec`, `end_sec`, `num_frames` (1..12, default 8), `player` (default "near").
   Tip: zoom tightly into the key action window (e.g., 1.5s–3.5s around a serve or stroke).
4. `compare_segments` — compares kinematic distributions (mean/std/delta/Cohen's d) between two
   groups of windows and saves a bar chart plot.
   Args: `group_a` (list of {{start_sec, end_sec}}), `group_b`, `metrics` (subset of {list(VALID_METRICS)}),
   `player`, `label_a`, `label_b`, `save_plot` (bool).
5. `run_python` — runs sandboxed Python with read-only `conn` (DuckDB), `POSES_PARQUET` (str),
   `RALLIES_PARQUET` (str), `np`, `pd`, `plt`, and `save_chart(filename)`.
   Query `conn.execute("SELECT ... FROM poses ...").fetchdf()` directly (no need for `read_parquet`).
   Write clean multi-line Python (never a dense single semicolon-separated line).
   Args: `python_code`. (Note: `poses` has columns `frame_idx`, `timestamp_sec`, `track_id`,
   `player_role`, `bbox_x1..y2`, `court_x_norm`, `court_y_norm`, `bbox_h_norm`, and
   `kp_<name>_x/y/conf` for the 17 COCO keypoints.)

Prior investigation steps:
{_format_steps(steps)}

Choose the single highest-value next hypothesis and tool call.
If this is the last iteration ({iteration} == {max_iterations}), prefer a decisive visual strip or
summary check.
"""


def build_inspection_prompt(
    *,
    question: str,
    plan: HypothesisPlan,
    tool_ok: bool,
    tool_output: str,
    saved_images: list[str],
    iteration: int,
    max_iterations: int,
) -> str:
    """Build the inspection prompt (paired with contact-sheet images when available)."""
    img_note = (
        f"Attached images ({len(saved_images)}): {saved_images}. Inspect them carefully."
        if saved_images
        else "No images attached for this step (text/numeric evidence only)."
    )
    return f"""\
User question: {question}
Iteration: {iteration} / {max_iterations}

Hypothesis tested: {plan.hypothesis}
Rationale: {plan.rationale}
Tool called: {plan.tool_name} (ok={tool_ok})
{img_note}

Tool output:
{tool_output}

Evaluate the hypothesis against the evidence above.
- Remember: strong answers combine deterministic kinematic measurements (exact angles/timestamps)
  with visual verification from a zoomed contact sheet (`sample_player_strip`).
- If you are on iteration {iteration} of {max_iterations} and have not yet verified visually (or a
  key hypothesis remains open/refuted), set `action="pivot"` and name the specific `next_angle`.
- If you have converged on solid evidence (or if {iteration} == {max_iterations}), set `action="synthesize"`.
"""


def build_synthesis_prompt(
    *,
    question: str,
    meta: SessionMetadata,
    steps: list[StepRecord],
    attached_images: list[str],
) -> str:
    """Build the final synthesis prompt."""
    return f"""\
User question: {question}

Session: {meta.session_id} ({meta.width}x{meta.height} @ {meta.fps:.2f} fps, {meta.duration_sec:.2f}s,
pose_model={meta.pose_model})
Attached images for final review: {attached_images}

Full investigation trace:
{_format_steps(steps)}

Write a clear, concise, coaching-focused final response containing:
1. **Direct answer / key takeaways** (2–4 bullets grounded in exact numbers & timestamps).
2. **Evidence & biomechanics breakdown** (measured angles, peak/min timings, and what is visible in
   the contact sheets).
3. **Actionable cues** (1–3 practical adjustments based on the observed evidence).
4. **Saved artifacts & caveats** (list image paths in `outputs/` and note 2D camera-angle limits).
"""
