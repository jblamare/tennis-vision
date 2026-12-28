"""Statistical comparison and plotting tool for two sets of video time windows."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from tennis_vision.store import SessionStore
from tennis_vision.tools.kinematics import compute_frame_kinematics

VALID_METRICS: tuple[str, ...] = (
    "left_knee_deg",
    "right_knee_deg",
    "left_elbow_deg",
    "right_elbow_deg",
    "left_shoulder_deg",
    "right_shoulder_deg",
    "torso_lean_deg",
    "hip_height_norm",
    "wrist_peak_height_norm",
)


def _fetch_group_kinematics(
    store: SessionStore,
    session_id: str,
    windows: list[tuple[float, float]],
    player: str,
    min_conf: float,
) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for start_sec, end_sec in windows:
        lo, hi = (float(start_sec), float(end_sec))
        if hi < lo:
            lo, hi = hi, lo
        df = store.query_poses(session_id, lo, hi, player=player)
        if not df.empty:
            frames.append(df)
    if not frames:
        return compute_frame_kinematics(pd.DataFrame(), min_conf=min_conf)
    combined = (
        pd.concat(frames, ignore_index=True)
        .drop_duplicates(subset=["frame_idx"], keep="first")
        .sort_values("frame_idx")
        .reset_index(drop=True)
    )
    return compute_frame_kinematics(combined, min_conf=min_conf)


def _cohens_d(a: np.ndarray, b: np.ndarray) -> float | None:
    if len(a) < 2 or len(b) < 2:
        return None
    var_a = float(np.var(a, ddof=1))
    var_b = float(np.var(b, ddof=1))
    pooled_num = (len(a) - 1) * var_a + (len(b) - 1) * var_b
    pooled_den = len(a) + len(b) - 2
    if pooled_den <= 0:
        return None
    pooled_std = float(np.sqrt(pooled_num / pooled_den))
    if pooled_std <= 1e-9:
        return None
    return round(float((np.mean(b) - np.mean(a)) / pooled_std), 3)


def _save_comparison_plot(
    comparisons: dict[str, dict[str, float | int | None]],
    label_a: str,
    label_b: str,
    dest: Path,
) -> Path | None:
    plottable = [
        (metric, stats)
        for metric, stats in comparisons.items()
        if stats["mean_a"] is not None or stats["mean_b"] is not None
    ]
    if not plottable:
        return None

    labels = [m.replace("_deg", " (°)").replace("_norm", " (norm)") for m, _ in plottable]
    means_a = [float(s["mean_a"] or 0.0) for _, s in plottable]
    stds_a = [float(s["std_a"] or 0.0) for _, s in plottable]
    means_b = [float(s["mean_b"] or 0.0) for _, s in plottable]
    stds_b = [float(s["std_b"] or 0.0) for _, s in plottable]

    x = np.arange(len(labels))
    width = 0.36
    fig, ax = plt.subplots(figsize=(max(7.0, 1.3 * len(labels)), 4.6))
    ax.bar(x - width / 2, means_a, width, yerr=stds_a, label=label_a, capsize=3, color="#2563eb")
    ax.bar(x + width / 2, means_b, width, yerr=stds_b, label=label_b, capsize=3, color="#ea580c")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=22, ha="right", fontsize=9)
    ax.set_ylabel("Value (mean ± std)")
    ax.set_title(f"Kinematic Comparison: {label_a} vs {label_b}")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend()

    dest.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(dest, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return dest


def compare_segments(
    store: SessionStore,
    session_id: str,
    group_a: list[tuple[float, float]],
    group_b: list[tuple[float, float]],
    metrics: list[str] | None = None,
    *,
    player: str = "near",
    label_a: str = "Group A",
    label_b: str = "Group B",
    save_plot: bool = True,
    outputs_dir: Path = Path("outputs"),
    plot_name: str | None = None,
    min_conf: float = 0.3,
) -> dict[str, Any]:
    """Compare kinematic distributions between two sets of time windows."""
    chosen_metrics = list(metrics) if metrics else list(VALID_METRICS)
    invalid = [m for m in chosen_metrics if m not in VALID_METRICS]
    if invalid:
        raise ValueError(f"Unknown metric(s): {invalid}. Valid metrics: {list(VALID_METRICS)}")

    df_a = _fetch_group_kinematics(store, session_id, group_a, player, min_conf)
    df_b = _fetch_group_kinematics(store, session_id, group_b, player, min_conf)

    comparisons: dict[str, dict[str, float | int | None]] = {}
    for metric in chosen_metrics:
        vals_a = df_a[metric].dropna().to_numpy(dtype=float) if not df_a.empty else np.array([])
        vals_b = df_b[metric].dropna().to_numpy(dtype=float) if not df_b.empty else np.array([])
        mean_a = round(float(np.mean(vals_a)), 2) if len(vals_a) else None
        std_a = round(float(np.std(vals_a, ddof=0)), 2) if len(vals_a) else None
        mean_b = round(float(np.mean(vals_b)), 2) if len(vals_b) else None
        std_b = round(float(np.std(vals_b, ddof=0)), 2) if len(vals_b) else None
        delta = (
            round(float(np.mean(vals_b) - np.mean(vals_a)), 2)
            if len(vals_a) and len(vals_b)
            else None
        )
        comparisons[metric] = {
            "mean_a": mean_a,
            "std_a": std_a,
            "n_a": len(vals_a),
            "mean_b": mean_b,
            "std_b": std_b,
            "n_b": len(vals_b),
            "delta_b_minus_a": delta,
            "effect_size_d": _cohens_d(vals_a, vals_b),
        }

    result: dict[str, Any] = {
        "session_id": session_id,
        "player": player,
        "label_a": label_a,
        "label_b": label_b,
        "n_frames_a": len(df_a),
        "n_frames_b": len(df_b),
        "metrics": comparisons,
    }

    if save_plot:
        filename = Path(plot_name).name if plot_name else f"{session_id}_compare.png"
        if Path(filename).suffix.lower() not in {".png", ".svg", ".jpg", ".jpeg"}:
            filename = f"{filename}.png"
        plot_path = _save_comparison_plot(comparisons, label_a, label_b, Path(outputs_dir) / filename)
        if plot_path is not None:
            result["plot_path"] = str(plot_path)

    return result
