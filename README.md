# tennis-vision

Local-first Python multimodal workflow for analyzing smartphone or tripod tennis footage.

Split into two layers:
- **Tier 1 (Local Pre-Indexer, runs once per video):** motion/hysteresis rally segmentation + `ultralytics` `yolo26s-pose.pt` (`imgsz=960`, `botsort.yaml`) player tracking and COCO-17 keypoints cached to Parquet + DuckDB (`data/sessions/<session_id>/`).
- **Tier 2 (Active-Vision Investigator Agent):** bounded **Observe -> Hypothesize -> Query CV -> Inspect & Pivot -> Synthesize** loop (max 6 iterations) using `google-genai` (`gemini-helium` by default) with on-demand player-cropped contact sheets, pose kinematics, segment comparisons, sandboxed Python/DuckDB analysis, and JSONL traces.

## Agent Architecture (LangGraph)

Built with `StateGraph` in `src/tennis_vision/agent/graph.py`:

```mermaid
graph TD
    __start__([__start__]):::first
    observe_triage(observe_triage)
    hypothesize(hypothesize)
    execute_cv(execute_cv)
    inspect_and_pivot(inspect_and_pivot)
    synthesize(synthesize)
    __end__([__end__]):::last
    __start__ --> observe_triage
    observe_triage --> hypothesize
    hypothesize --> execute_cv
    execute_cv --> inspect_and_pivot
    inspect_and_pivot -.->|"pivot (iter < max)"| hypothesize
    inspect_and_pivot -.->|"synthesize / max iter"| synthesize
    synthesize --> __end__
    classDef default fill:#f2f0ff,line-height:1.2
    classDef first fill-opacity:0
    classDef last fill:#bfb6fc
```

**Investigation Loop (Cyclic, bounded to `max_iterations=6`):**

1. **Observe & Triage (`observe_triage`)** — Deterministically loads session metadata, the DuckDB rally timeline, and per-player role coverage (`near`, `far`, `other`) with zero LLM tokens so the loop starts grounded in exact timestamps.
2. **Hypothesize (`hypothesize`)** — Forms one concrete, testable biomechanical or tactical hypothesis and selects a single targeted CV or Python tool call (`HypothesisPlan`).
3. **Execute CV (`execute_cv`)** — Runs the selected tool locally against the DuckDB/Parquet cache and source video, capturing structured summaries, key event timestamps, and any generated PNG strips or charts (catching tool errors so the agent can recover).
4. **Inspect & Pivot (`inspect_and_pivot`)** — Routes to the VLM (`VLM_MODEL`) whenever images were generated (otherwise the text planner), marks the hypothesis `supported`, `refuted`, `inconclusive`, or `error`, records grounded `visual_observations`, and either pivots to a concrete `next_angle` or transitions to synthesis once evidence converges (or `max_iterations` is reached).
5. **Synthesize (`synthesize`)** — Attaches up to the 2 most recent saved images and outputs a concise, coaching-focused critique citing exact video timestamps, measured kinematic numbers/deltas, visual observations, saved artifact paths, and 2D projection/tracking caveats.

### Core Agent Tools

| Tool | Purpose & Safety |
| --- | --- |
| `list_rallies` | Returns detected rally start/end timestamps, durations, motion stats, and court-position summaries from DuckDB. |
| `compute_pose_kinematics(start_sec, end_sec, player)` | Computes deterministic COCO-17 joint angles (`knee`, `elbow`, `shoulder`, `torso_lean`), normalized heights (`hip`, `wrist_peak`), and key event timestamps (`min`/`max`). |
| `sample_player_strip(start_sec, end_sec, num_frames, player)` | Exports a tight, player-centered contact-sheet PNG (`num_frames` clamped to `1..12`, width capped at `MAX_STRIP_WIDTH=1280`) with skeleton and `K`/`S` angle overlays for VLM inspection. |
| `compare_segments(group_a, group_b, metrics, player, ...)` | Computes mean, std, delta (`B - A`), and Cohen's *d* across two sets of time windows and optionally saves a side-by-side bar chart PNG under `outputs/`. |
| `run_python(python_code)` | Runs Python in an isolated subprocess (`timeout=20s`) with pre-loaded read-only DuckDB `conn`, string paths `POSES_PARQUET`/`RALLIES_PARQUET`, `pandas`, `numpy`, `matplotlib` (`Agg`), `save_chart(filename)` under `outputs/`, and a blocklist for forbidden ops (`subprocess`, `socket`, `urllib`, `requests`, `httpx`, `shutil.rmtree`, `os.system`, `os.remove`, `os.unlink`). |

### LLM / VLM Provider Configuration

`src/tennis_vision/agent/llm.py` exposes a model-agnostic `MultimodalLLMClient` protocol with a `GeminiMultimodalClient` implementation (`google-genai`, `120s` HTTP timeout, skips `thought` parts, downscales attached images to `MAX_STRIP_WIDTH`). Configure via `.env` (or environment variables):

```env
GEMINI_API_KEY=
GEMINI_MODEL=gemini-helium
VLM_MODEL=gemini-helium
LLM_PROVIDER=gemini
TENNIS_VISION_MODELS_DIR=~/.cache/ultralytics/weights
POSE_MODEL=yolo26s-pose.pt
POSE_IMGSZ=960
POSE_TRACKER=botsort.yaml
MAX_STRIP_WIDTH=1280
AGENT_MAX_ITERATIONS=6
```

Override models per run with `--model <model-id>` (planner) and `--vlm-model <model-id>` (image inspection/synthesis). To add another provider, implement `MultimodalLLMClient` (`generate_text` and `generate_structured`) and register it in `create_llm_clients()`.

### Outputs & Traces

- **Images & Charts:** Saved by `sample_player_strip`, `compare_segments`, and `run_python` (`save_chart(...)`) into `outputs/` (gitignored).
- **Traces:** Every `ask` run appends structured JSONL events (`run_start`, `triage`, `hypothesis`, `tool_result`, `inspection`, `synthesis`, `run_end`) with tool args, verdicts, and token counts to `traces/<run_id>.jsonl` (gitignored).

## Layout

```text
tennis-vision/
├── pyproject.toml           # uv + hatchling, ruff, pytest
├── .python-version          # 3.15
├── .env.example             # GEMINI_API_KEY, GEMINI_MODEL=gemini-helium, POSE_MODEL, etc.
├── src/tennis_vision/
│   ├── config.py            # Pydantic Settings + shared weights cache resolver
│   ├── schemas.py           # COCO-17 constants & Pydantic models
│   ├── store.py             # Per-session Parquet + DuckDB query layer
│   ├── cli.py               # Typer + Rich CLI (`index`, `rallies`, `smoke`, `ask`)
│   ├── indexing/
│   │   ├── video.py         # OpenCV metadata probe & sequential frame sampling
│   │   ├── segmentation.py  # Motion/hysteresis rally vs. dead-time segmentation
│   │   ├── pose.py          # yolo26s-pose + BoT-SORT + player role assignment
│   │   ├── ball_tracker.py  # Optional BallTracker protocol hook
│   │   └── pipeline.py      # Tier 1 orchestrator -> Parquet + DuckDB
│   ├── tools/
│   │   ├── kinematics.py    # Deterministic joint angles & height ratios
│   │   ├── visuals.py       # Player-cropped contact-sheet PNG exporter
│   │   ├── compare.py       # Segment distribution comparison + bar chart
│   │   └── sandbox.py       # Read-only DuckDB/Parquet Python execution
│   └── agent/
│       ├── llm.py           # Provider-agnostic multimodal client + google-genai
│       ├── state.py         # HypothesisPlan, InspectionDecision, StepRecord, AgentResult
│       ├── prompts.py       # Planner, VLM inspector, and synthesizer prompts
│       ├── trace.py         # Append-only JSONL trace logger
│       └── graph.py         # LangGraph StateGraph active-vision investigation loop
└── tests/                   # Unit tests + test_smoke.py (live session checks)
```

## Setup

```bash
uv sync --python 3.15
cp .env.example .env
# Add GEMINI_API_KEY=... to .env
```

Weights are resolved from `~/.cache/ultralytics/weights` by default (`TENNIS_VISION_MODELS_DIR`), shared laptop-wide.

## Usage

```bash
# Index a video once into data/sessions/<session_id>/
uv run tennis-vision index data/samples/serve_sample.mp4 --session-id serve_sample

# List detected rallies from DuckDB
uv run tennis-vision rallies serve_sample

# Run the Tier 1 smoke test (index -> DuckDB query -> kinematics -> contact sheet PNG)
uv run tennis-vision smoke data/samples/serve_sample.mp4 --session-id serve_sample

# Ask the active-vision investigator agent
uv run tennis-vision ask serve_sample "Analyze my serve mechanics: knee bend, toss height, trophy position, and torso lean"
```

## Checks

```bash
uv run ruff check src tests
uv run pytest -v
```

`tests/test_smoke.py` runs live checks against a locally cached `serve_sample` session in `data/sessions/` and skips cleanly if none is indexed.
