"""Typed Pydantic schemas for the active-vision investigation state machine."""

from __future__ import annotations

from typing import Any, Literal, TypedDict

from pydantic import BaseModel, Field

from tennis_vision.agent.llm import TokenUsage
from tennis_vision.schemas import SessionMetadata

ToolName = Literal[
    "list_rallies",
    "sample_player_strip",
    "compute_pose_kinematics",
    "compare_segments",
    "run_python",
]


class TimeWindow(BaseModel):
    """Inclusive timestamp range in seconds."""

    start_sec: float
    end_sec: float


class HypothesisPlan(BaseModel):
    """One testable hypothesis and the targeted CV tool call to evaluate it."""

    hypothesis: str
    rationale: str
    tool_name: ToolName
    start_sec: float | None = None
    end_sec: float | None = None
    num_frames: int | None = None
    player: str | None = None
    group_a: list[TimeWindow] | None = None
    group_b: list[TimeWindow] | None = None
    metrics: list[str] | None = None
    label_a: str | None = None
    label_b: str | None = None
    save_plot: bool | None = None
    python_code: str | None = None


class InspectionDecision(BaseModel):
    """Evaluation of tool output (and any attached visual contact sheet)."""

    verdict: Literal["supported", "refuted", "inconclusive", "error"]
    visual_observations: str | None = None
    key_finding: str
    action: Literal["pivot", "synthesize"]
    next_angle: str | None = None


class StepRecord(BaseModel):
    """Persisted record for a single Observe -> Hypothesize -> Query -> Inspect step."""

    iteration: int
    hypothesis: str
    rationale: str
    tool_name: str
    tool_args: dict[str, Any] = Field(default_factory=dict)
    tool_ok: bool
    output_summary: str
    saved_images: list[str] = Field(default_factory=list)
    verdict: str
    visual_observations: str | None = None
    key_finding: str
    action: str
    next_angle: str | None = None
    tokens_used: int = 0


class AgentResult(BaseModel):
    """Final output returned by `run_investigator()`."""

    session_id: str
    question: str
    answer: str
    steps: list[StepRecord] = Field(default_factory=list)
    saved_images: list[str] = Field(default_factory=list)
    total_tokens: TokenUsage = Field(default_factory=TokenUsage)
    trace_path: str


class InvestigatorState(TypedDict, total=False):
    """LangGraph state dictionary passed across investigation nodes."""

    session_id: str
    question: str
    max_iterations: int
    iteration: int
    meta: SessionMetadata
    rallies: list[dict[str, Any]]
    role_summary: str
    current_plan: HypothesisPlan
    current_plan_tokens: TokenUsage
    current_tool_ok: bool
    current_tool_output: str
    current_tool_args: dict[str, Any]
    current_saved_images: list[str]
    steps: list[StepRecord]
    saved_images: list[str]
    last_decision: InspectionDecision
    next_angle: str | None
    total_tokens: TokenUsage
    final_answer: str
