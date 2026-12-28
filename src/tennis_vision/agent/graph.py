"""LangGraph workflow implementing the bounded active-vision investigation loop."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from langgraph.graph import END, START, StateGraph

from tennis_vision.agent.llm import MultimodalLLMClient, TokenUsage
from tennis_vision.agent.prompts import (
    INSPECTOR_SYSTEM,
    PLANNER_SYSTEM,
    SYNTHESIZER_SYSTEM,
    build_hypothesis_prompt,
    build_inspection_prompt,
    build_synthesis_prompt,
)
from tennis_vision.agent.state import (
    AgentResult,
    HypothesisPlan,
    InspectionDecision,
    InvestigatorState,
    StepRecord,
)
from tennis_vision.agent.trace import TraceLogger
from tennis_vision.store import SessionStore
from tennis_vision.tools.compare import compare_segments
from tennis_vision.tools.kinematics import compute_pose_kinematics
from tennis_vision.tools.sandbox import run_python
from tennis_vision.tools.visuals import sample_player_strip


def _role_summary(store: SessionStore, session_id: str) -> str:
    df = store.query_sql(
        session_id,
        """
        SELECT
            player_role,
            COUNT(DISTINCT track_id) AS tracks,
            COUNT(*) AS rows,
            ROUND(MIN(timestamp_sec), 2) AS min_t,
            ROUND(MAX(timestamp_sec), 2) AS max_t
        FROM poses
        GROUP BY player_role
        ORDER BY rows DESC
        """,
    )
    if df.empty:
        return "No pose detections cached."
    return df.to_string(index=False)


def _event_timestamps(frame_df: pd.DataFrame) -> dict[str, dict[str, float] | None]:
    if frame_df.empty:
        return {}
    events: dict[str, dict[str, float] | None] = {}
    checks = (
        ("min_left_knee", "left_knee_deg", "min"),
        ("min_right_knee", "right_knee_deg", "min"),
        ("max_left_shoulder", "left_shoulder_deg", "max"),
        ("max_right_shoulder", "right_shoulder_deg", "max"),
        ("max_torso_lean", "torso_lean_deg", "max"),
        ("peak_wrist_height", "wrist_peak_height_norm", "max"),
        ("lowest_hip_height", "hip_height_norm", "min"),
    )
    for label, col, agg in checks:
        series = frame_df[col].dropna()
        if series.empty:
            events[label] = None
            continue
        idx = int(series.idxmin() if agg == "min" else series.idxmax())
        val = float(frame_df.loc[idx, col])
        ts = float(frame_df.loc[idx, "timestamp_sec"])
        events[label] = {
            "timestamp_sec": round(ts, 2),
            "value": round(val, 2) if np.isfinite(val) else 0.0,
        }
    return events


def execute_tool(
    store: SessionStore,
    session_id: str,
    plan: HypothesisPlan,
    *,
    iteration: int,
    outputs_dir: Path,
    max_strip_width: int,
) -> tuple[bool, str, list[str], dict[str, Any]]:
    """Execute the single CV or Python tool requested by `plan`."""
    meta = store.load_meta(session_id)
    player = plan.player or "near"

    try:
        if plan.tool_name == "list_rallies":
            rallies = store.list_rallies(session_id)
            return True, json.dumps(rallies, indent=2, default=str), [], {}

        if plan.tool_name == "compute_pose_kinematics":
            start_sec = float(plan.start_sec) if plan.start_sec is not None else 0.0
            end_sec = float(plan.end_sec) if plan.end_sec is not None else meta.duration_sec
            summary, frame_df = compute_pose_kinematics(
                store, session_id, start_sec=start_sec, end_sec=end_sec, player=player
            )
            payload = summary.model_dump()
            payload["key_events"] = _event_timestamps(frame_df)
            args = {"start_sec": start_sec, "end_sec": end_sec, "player": player}
            return True, json.dumps(payload, indent=2), [], args

        if plan.tool_name == "sample_player_strip":
            start_sec = float(plan.start_sec) if plan.start_sec is not None else 0.0
            end_sec = float(plan.end_sec) if plan.end_sec is not None else meta.duration_sec
            num_frames = max(1, min(12, int(plan.num_frames or 8)))
            out_path = (
                Path(outputs_dir)
                / f"{session_id}_iter{iteration}_{player}_{start_sec:.1f}-{end_sec:.1f}s.png"
            )
            saved = sample_player_strip(
                store,
                session_id,
                start_sec=start_sec,
                end_sec=end_sec,
                num_frames=num_frames,
                crop_player=player,
                output_path=out_path,
                max_width=max_strip_width,
            )
            args = {
                "start_sec": start_sec,
                "end_sec": end_sec,
                "num_frames": num_frames,
                "player": player,
            }
            msg = (
                f"Saved contact sheet ({num_frames} frames, {start_sec:.2f}s–{end_sec:.2f}s, "
                f"player='{player}') to {saved}"
            )
            return True, msg, [str(saved)], args

        if plan.tool_name == "compare_segments":
            group_a = [(w.start_sec, w.end_sec) for w in (plan.group_a or [])]
            group_b = [(w.start_sec, w.end_sec) for w in (plan.group_b or [])]
            if not group_a or not group_b:
                return (
                    False,
                    "compare_segments requires non-empty group_a and group_b time windows.",
                    [],
                    {"group_a": group_a, "group_b": group_b},
                )
            save_plot = True if plan.save_plot is None else bool(plan.save_plot)
            res = compare_segments(
                store,
                session_id,
                group_a=group_a,
                group_b=group_b,
                metrics=plan.metrics,
                player=player,
                label_a=plan.label_a or "Group A",
                label_b=plan.label_b or "Group B",
                save_plot=save_plot,
                outputs_dir=Path(outputs_dir),
                plot_name=f"{session_id}_iter{iteration}_compare.png",
            )
            images = [res["plot_path"]] if res.get("plot_path") else []
            args = {
                "group_a": group_a,
                "group_b": group_b,
                "metrics": plan.metrics,
                "player": player,
                "label_a": plan.label_a or "Group A",
                "label_b": plan.label_b or "Group B",
            }
            return True, json.dumps(res, indent=2), images, args

        if plan.tool_name == "run_python":
            code = plan.python_code or ""
            res = run_python(store, session_id, code, outputs_dir=Path(outputs_dir))
            ok = bool(res["ok"])
            text = json.dumps(res, indent=2)
            images = list(res.get("saved_charts", []))
            return ok, text, images, {"python_code": code}

        return False, f"Unsupported tool: {plan.tool_name}", [], {}
    except Exception as exc:  # noqa: BLE001 - report tool errors back to the agent loop
        return False, f"Tool '{plan.tool_name}' failed: {exc}", [], {}


def build_investigator_graph(
    *,
    store: SessionStore,
    planner_client: MultimodalLLMClient,
    vlm_client: MultimodalLLMClient | None = None,
    tracer: TraceLogger,
    outputs_dir: Path = Path("outputs"),
    max_strip_width: int = 1280,
    on_progress: Callable[[str], None] | None = None,
) -> Any:
    """Compile and return the LangGraph StateGraph for the active-vision investigator."""
    visual_client = vlm_client or planner_client

    def _emit(msg: str) -> None:
        if on_progress is not None:
            on_progress(msg)

    def observe_triage(state: InvestigatorState) -> dict[str, Any]:
        sid = state["session_id"]
        meta = store.load_meta(sid)
        rallies = store.list_rallies(sid)
        role_summary = _role_summary(store, sid)
        tracer.log("triage", rallies=rallies, role_summary=role_summary)
        _emit(f"Triage complete: {len(rallies)} rally segment(s), {meta.num_pose_rows} pose rows.")
        return {
            "meta": meta,
            "rallies": rallies,
            "role_summary": role_summary,
            "iteration": 0,
            "steps": [],
            "saved_images": [],
            "next_angle": None,
            "total_tokens": TokenUsage(),
        }

    def hypothesize(state: InvestigatorState) -> dict[str, Any]:
        iteration = state.get("iteration", 0) + 1
        max_iterations = state.get("max_iterations", 6)
        _emit(f"[iter {iteration}/{max_iterations}] planning hypothesis...")
        plan_prompt = build_hypothesis_prompt(
            question=state["question"],
            meta=state["meta"],
            rallies=state["rallies"],
            role_summary=state["role_summary"],
            steps=state.get("steps", []),
            iteration=iteration,
            max_iterations=max_iterations,
            next_angle=state.get("next_angle"),
        )
        plan, plan_usage = planner_client.generate_structured(
            plan_prompt,
            HypothesisPlan,
            system_instruction=PLANNER_SYSTEM,
            temperature=0.2,
        )
        total_usage = state.get("total_tokens", TokenUsage()) + plan_usage
        tracer.log(
            "hypothesis",
            iteration=iteration,
            plan=plan.model_dump(),
            tokens=plan_usage.model_dump(),
        )
        return {
            "iteration": iteration,
            "current_plan": plan,
            "current_plan_tokens": plan_usage,
            "total_tokens": total_usage,
        }

    def execute_cv(state: InvestigatorState) -> dict[str, Any]:
        iteration = state["iteration"]
        max_iterations = state.get("max_iterations", 6)
        plan = state["current_plan"]
        _emit(f"[iter {iteration}/{max_iterations}] tool -> {plan.tool_name}")

        tool_ok, tool_output, new_images, tool_args = execute_tool(
            store,
            state["session_id"],
            plan,
            iteration=iteration,
            outputs_dir=outputs_dir,
            max_strip_width=max_strip_width,
        )
        all_images = list(state.get("saved_images", []))
        all_images.extend(img for img in new_images if img not in all_images)
        tracer.log(
            "tool_result",
            iteration=iteration,
            tool_name=plan.tool_name,
            tool_args=tool_args,
            tool_ok=tool_ok,
            saved_images=new_images,
            output_preview=tool_output[:2000],
        )
        return {
            "current_tool_ok": tool_ok,
            "current_tool_output": tool_output,
            "current_tool_args": tool_args,
            "current_saved_images": new_images,
            "saved_images": all_images,
        }

    def inspect_and_pivot(state: InvestigatorState) -> dict[str, Any]:
        iteration = state["iteration"]
        max_iterations = state.get("max_iterations", 6)
        plan = state["current_plan"]
        saved_images = state.get("current_saved_images", [])
        tool_ok = state["current_tool_ok"]
        tool_output = state["current_tool_output"]

        img_paths = [Path(p) for p in saved_images if Path(p).exists()]
        inspect_client = visual_client if img_paths else planner_client
        inspect_prompt = build_inspection_prompt(
            question=state["question"],
            plan=plan,
            tool_ok=tool_ok,
            tool_output=tool_output,
            saved_images=saved_images,
            iteration=iteration,
            max_iterations=max_iterations,
        )
        decision, inspect_usage = inspect_client.generate_structured(
            inspect_prompt,
            InspectionDecision,
            images=img_paths or None,
            system_instruction=INSPECTOR_SYSTEM,
            temperature=0.1,
        )
        plan_usage = state.get("current_plan_tokens", TokenUsage())
        step_tokens = plan_usage.total_tokens + inspect_usage.total_tokens
        total_usage = state.get("total_tokens", TokenUsage()) + inspect_usage

        tracer.log(
            "inspection",
            iteration=iteration,
            model=inspect_client.model,
            decision=decision.model_dump(),
            tokens=inspect_usage.model_dump(),
        )
        _emit(
            f"[iter {iteration}/{max_iterations}] ok={tool_ok} verdict={decision.verdict} "
            f"action={decision.action} tokens={step_tokens}"
        )

        record = StepRecord(
            iteration=iteration,
            hypothesis=plan.hypothesis,
            rationale=plan.rationale,
            tool_name=plan.tool_name,
            tool_args=state.get("current_tool_args", {}),
            tool_ok=tool_ok,
            output_summary=tool_output[:1500],
            saved_images=saved_images,
            verdict=decision.verdict,
            visual_observations=decision.visual_observations,
            key_finding=decision.key_finding,
            action=decision.action,
            next_angle=decision.next_angle,
            tokens_used=step_tokens,
        )
        return {
            "steps": [*state.get("steps", []), record],
            "last_decision": decision,
            "next_angle": decision.next_angle,
            "total_tokens": total_usage,
        }

    def should_continue(state: InvestigatorState) -> str:
        decision = state["last_decision"]
        if decision.action == "pivot" and state["iteration"] < state.get("max_iterations", 6):
            return "hypothesize"
        return "synthesize"

    def synthesize(state: InvestigatorState) -> dict[str, Any]:
        all_images = state.get("saved_images", [])
        synth_image_strs = [p for p in all_images[-2:] if Path(p).exists()]
        synth_img_paths = [Path(p) for p in synth_image_strs]
        synth_client = visual_client if synth_img_paths else planner_client
        _emit(f"Synthesizing final answer ({len(synth_img_paths)} attached image(s))...")
        synth_prompt = build_synthesis_prompt(
            question=state["question"],
            meta=state["meta"],
            steps=state.get("steps", []),
            attached_images=synth_image_strs,
        )
        answer, synth_usage = synth_client.generate_text(
            synth_prompt,
            images=synth_img_paths or None,
            system_instruction=SYNTHESIZER_SYSTEM,
            temperature=0.2,
        )
        total_usage = state.get("total_tokens", TokenUsage()) + synth_usage
        tracer.log(
            "synthesis",
            model=synth_client.model,
            attached_images=synth_image_strs,
            tokens=synth_usage.model_dump(),
        )
        return {
            "final_answer": answer.strip(),
            "total_tokens": total_usage,
        }

    workflow = StateGraph(InvestigatorState)
    workflow.add_node("observe_triage", observe_triage)
    workflow.add_node("hypothesize", hypothesize)
    workflow.add_node("execute_cv", execute_cv)
    workflow.add_node("inspect_and_pivot", inspect_and_pivot)
    workflow.add_node("synthesize", synthesize)

    workflow.add_edge(START, "observe_triage")
    workflow.add_edge("observe_triage", "hypothesize")
    workflow.add_edge("hypothesize", "execute_cv")
    workflow.add_edge("execute_cv", "inspect_and_pivot")
    workflow.add_conditional_edges(
        "inspect_and_pivot",
        should_continue,
        {"hypothesize": "hypothesize", "synthesize": "synthesize"},
    )
    workflow.add_edge("synthesize", END)
    return workflow.compile()


def run_investigator(
    session_id: str,
    question: str,
    *,
    store: SessionStore,
    planner_client: MultimodalLLMClient,
    vlm_client: MultimodalLLMClient | None = None,
    outputs_dir: Path = Path("outputs"),
    traces_dir: Path = Path("traces"),
    max_iterations: int = 6,
    max_strip_width: int = 1280,
    on_progress: Callable[[str], None] | None = None,
) -> AgentResult:
    """Execute the LangGraph active-vision investigation loop and log traces to JSONL."""
    visual_client = vlm_client or planner_client
    tracer = TraceLogger(traces_dir=traces_dir, session_id=session_id)
    graph = build_investigator_graph(
        store=store,
        planner_client=planner_client,
        vlm_client=visual_client,
        tracer=tracer,
        outputs_dir=outputs_dir,
        max_strip_width=max_strip_width,
        on_progress=on_progress,
    )

    tracer.log(
        "run_start",
        question=question,
        planner_model=planner_client.model,
        vlm_model=visual_client.model,
        max_iterations=max_iterations,
    )

    final_state = graph.invoke(
        {
            "session_id": session_id,
            "question": question,
            "max_iterations": max(1, max_iterations),
        }
    )

    steps = list(final_state.get("steps", []))
    saved_images = list(final_state.get("saved_images", []))
    total_usage = final_state.get("total_tokens", TokenUsage())
    tracer.log(
        "run_end",
        iterations=len(steps),
        total_tokens=total_usage.model_dump(),
        saved_images=saved_images,
    )

    return AgentResult(
        session_id=session_id,
        question=question,
        answer=final_state.get("final_answer", ""),
        steps=steps,
        saved_images=saved_images,
        total_tokens=total_usage,
        trace_path=str(tracer.path),
    )
