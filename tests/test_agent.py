"""Unit tests for the active-vision agent workflow and JSONL tracing."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, TypeVar

import cv2
import numpy as np
import pandas as pd
from pydantic import BaseModel

from tennis_vision.agent.graph import build_investigator_graph, run_investigator
from tennis_vision.agent.llm import TokenUsage
from tennis_vision.agent.state import HypothesisPlan, InspectionDecision
from tennis_vision.agent.trace import TraceLogger
from tennis_vision.indexing.pose import assign_player_roles, empty_poses_df
from tennis_vision.schemas import SessionMetadata
from tennis_vision.store import SessionStore

T = TypeVar("T", bound=BaseModel)


class FakeMultimodalClient:
    """Deterministic fake client recording prompts and attached image paths."""

    provider = "fake"

    def __init__(
        self,
        model: str,
        structured_responses: list[BaseModel],
        text_response: str = "Final coaching critique.",
    ) -> None:
        self.model = model
        self._structured = list(structured_responses)
        self._text = text_response
        self.calls: list[dict[str, Any]] = []

    def generate_text(
        self,
        prompt: str,
        *,
        images: list[Path] | None = None,
        system_instruction: str | None = None,
        temperature: float | None = None,
    ) -> tuple[str, TokenUsage]:
        self.calls.append({"kind": "text", "prompt": prompt, "images": [str(p) for p in images or []]})
        return self._text, TokenUsage(prompt_tokens=100, output_tokens=50, total_tokens=150)

    def generate_structured(
        self,
        prompt: str,
        schema: type[T],
        *,
        images: list[Path] | None = None,
        system_instruction: str | None = None,
        temperature: float | None = None,
    ) -> tuple[T, TokenUsage]:
        self.calls.append(
            {
                "kind": "structured",
                "schema": schema.__name__,
                "prompt": prompt,
                "images": [str(p) for p in images or []],
            }
        )
        resp = self._structured.pop(0)
        assert isinstance(resp, schema)
        return resp, TokenUsage(prompt_tokens=80, output_tokens=40, total_tokens=120)


def _create_tiny_video_session(tmp_path: Path) -> SessionStore:
    video_path = tmp_path / "tiny.mp4"
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (320, 240))
    for i in range(20):
        frame = np.full((240, 320, 3), 30 + i * 5, dtype=np.uint8)
        writer.write(frame)
    writer.release()

    store = SessionStore(data_dir=tmp_path / "sessions")
    meta = SessionMetadata(
        session_id="tiny",
        video_path=str(video_path),
        width=320,
        height=240,
        fps=10.0,
        frame_count=20,
        duration_sec=2.0,
        pose_model="yolo26s-pose.pt",
        sample_fps=10.0,
        indexed_at="2026-12-28T00:00:00+00:00",
        num_rallies=1,
        num_pose_rows=4,
    )
    rallies_df = pd.DataFrame(
        [
            {
                "rally_id": 1,
                "start_sec": 0.0,
                "end_sec": 2.0,
                "duration_sec": 2.0,
                "start_frame": 0,
                "end_frame": 19,
                "mean_motion": 0.04,
                "peak_motion": 0.08,
                "near_mean_x": 0.5,
                "near_mean_y": 0.85,
                "far_mean_x": float("nan"),
                "far_mean_y": float("nan"),
                "num_pose_frames": 4,
            }
        ]
    )
    rows = []
    for fidx, ts in [(0, 0.0), (5, 0.5), (10, 1.0), (15, 1.5)]:
        row = {col: 0.0 for col in empty_poses_df().columns}
        row.update(
            {
                "session_id": "tiny",
                "rally_id": 1,
                "frame_idx": fidx,
                "timestamp_sec": ts,
                "track_id": 1,
                "player_role": "near",
                "det_conf": 0.9,
                "bbox_x1": 100.0,
                "bbox_y1": 50.0,
                "bbox_x2": 200.0,
                "bbox_y2": 220.0,
                "court_x_norm": 0.5,
                "court_y_norm": 0.85,
                "bbox_h_norm": 0.7,
                "kp_left_hip_x": 140.0,
                "kp_left_hip_y": 140.0,
                "kp_left_hip_conf": 0.9,
                "kp_left_knee_x": 140.0,
                "kp_left_knee_y": 180.0,
                "kp_left_knee_conf": 0.9,
                "kp_left_ankle_x": 170.0,
                "kp_left_ankle_y": 210.0,
                "kp_left_ankle_conf": 0.9,
            }
        )
        rows.append(row)

    store.save_session(meta, rallies_df, assign_player_roles(pd.DataFrame(rows)))
    return store


def test_agent_loop_pivots_calls_vlm_and_logs_trace(tmp_path: Path) -> None:
    store = _create_tiny_video_session(tmp_path)
    planner = FakeMultimodalClient(
        model="fake-planner",
        structured_responses=[
            # Iter 1: numeric kinematics plan
            HypothesisPlan(
                hypothesis="Check knee flexion timing.",
                rationale="Need baseline knee angles first.",
                tool_name="compute_pose_kinematics",
                start_sec=0.0,
                end_sec=2.0,
                player="near",
            ),
            # Iter 1 inspection (no images -> planner client)
            InspectionDecision(
                verdict="inconclusive",
                key_finding="Knee angle measured; need visual verification.",
                action="pivot",
                next_angle="Inspect zoomed contact sheet from 0.0s to 2.0s.",
            ),
            # Iter 2: visual strip plan
            HypothesisPlan(
                hypothesis="Visually verify posture and knee load.",
                rationale="Confirm kinematic angles visually.",
                tool_name="sample_player_strip",
                start_sec=0.0,
                end_sec=2.0,
                num_frames=4,
                player="near",
            ),
        ],
    )
    vlm = FakeMultimodalClient(
        model="fake-vlm",
        structured_responses=[
            # Iter 2 inspection (with image -> vlm client!)
            InspectionDecision(
                verdict="supported",
                visual_observations="Player loads knees clearly across frames.",
                key_finding="Visual and numeric evidence align.",
                action="synthesize",
            )
        ],
        text_response="Grounded serve analysis complete.",
    )

    result = run_investigator(
        "tiny",
        "Check my serve knee bend",
        store=store,
        planner_client=planner,
        vlm_client=vlm,
        outputs_dir=tmp_path / "outputs",
        traces_dir=tmp_path / "traces",
        max_iterations=6,
        max_strip_width=1024,
    )

    assert len(result.steps) == 2
    assert result.steps[0].action == "pivot"
    assert result.steps[1].action == "synthesize"
    assert len(result.saved_images) == 1
    assert Path(result.saved_images[0]).exists()
    assert result.answer == "Grounded serve analysis complete."
    assert result.total_tokens.total_tokens == 4 * 120 + 150

    # Confirm VLM actually received the PNG from sample_player_strip
    assert len(vlm.calls) == 2
    assert vlm.calls[0]["images"] == result.saved_images
    assert vlm.calls[1]["kind"] == "text"
    assert vlm.calls[1]["images"] == result.saved_images

    # Confirm JSONL trace records events properly
    trace_lines = [
        json.loads(line)
        for line in Path(result.trace_path).read_text(encoding="utf-8").splitlines()
    ]
    events = [rec["event"] for rec in trace_lines]
    assert "run_start" in events
    assert events.count("hypothesis") == 2
    assert events.count("tool_result") == 2
    assert events.count("inspection") == 2
    assert "synthesis" in events
    assert "run_end" in events


def test_agent_respects_max_iterations_cap(tmp_path: Path) -> None:
    store = _create_tiny_video_session(tmp_path)
    always_pivot = FakeMultimodalClient(
        model="fake-loop",
        structured_responses=[
            HypothesisPlan(
                hypothesis="Step 1 check",
                rationale="r1",
                tool_name="list_rallies",
            ),
            InspectionDecision(
                verdict="inconclusive",
                key_finding="still open",
                action="pivot",
                next_angle="check again",
            ),
            HypothesisPlan(
                hypothesis="Step 2 check",
                rationale="r2",
                tool_name="list_rallies",
            ),
            InspectionDecision(
                verdict="inconclusive",
                key_finding="still open",
                action="pivot",
                next_angle="check again",
            ),
        ],
        text_response="Stopped at max iterations.",
    )
    result = run_investigator(
        "tiny",
        "Test max iterations",
        store=store,
        planner_client=always_pivot,
        outputs_dir=tmp_path / "outputs",
        traces_dir=tmp_path / "traces",
        max_iterations=2,
    )
    assert len(result.steps) == 2
    assert result.answer == "Stopped at max iterations."


def test_build_investigator_graph_has_expected_nodes(tmp_path: Path) -> None:
    store = _create_tiny_video_session(tmp_path)
    fake = FakeMultimodalClient(model="fake", structured_responses=[])
    tracer = TraceLogger(traces_dir=tmp_path / "traces", session_id="tiny")
    graph = build_investigator_graph(
        store=store,
        planner_client=fake,
        tracer=tracer,
        outputs_dir=tmp_path / "outputs",
    )
    node_names = set(graph.get_graph().nodes)
    assert {
        "observe_triage",
        "hypothesize",
        "execute_cv",
        "inspect_and_pivot",
        "synthesize",
    }.issubset(node_names)
