"""Live smoke tests against a locally indexed session in `data/sessions/`."""

from __future__ import annotations

from pathlib import Path

import cv2
import pytest

from tennis_vision.config import get_settings
from tennis_vision.store import SessionStore
from tennis_vision.tools.kinematics import compute_pose_kinematics
from tennis_vision.tools.visuals import sample_player_strip

_REPO_ROOT = Path(__file__).resolve().parents[1]
_CONFIGURED_DATA_DIR = get_settings().data_dir
_DATA_DIR = (
    _CONFIGURED_DATA_DIR
    if _CONFIGURED_DATA_DIR.is_absolute()
    else _REPO_ROOT / _CONFIGURED_DATA_DIR
)
_STORE = SessionStore(data_dir=_DATA_DIR)


def _find_live_session() -> str | None:
    for candidate in ("serve_sample_26s_960", "serve_sample"):
        if not _STORE.exists(candidate):
            continue
        meta = _STORE.load_meta(candidate)
        if Path(meta.video_path).exists():
            return candidate
    return None


_SESSION_ID = _find_live_session()

pytestmark = pytest.mark.skipif(
    _SESSION_ID is None,
    reason="No locally indexed serve_sample session with source video found in data/sessions/",
)


def test_live_session_rallies_and_poses() -> None:
    assert _SESSION_ID is not None
    rallies = _STORE.list_rallies(_SESSION_ID)
    assert len(rallies) >= 1

    rally = rallies[0]
    assert float(rally["duration_sec"]) > 0.0
    assert int(rally["num_pose_frames"]) > 0

    poses_df = _STORE.query_poses(
        _SESSION_ID,
        float(rally["start_sec"]),
        float(rally["end_sec"]),
        player="near",
    )
    assert not poses_df.empty


def test_live_session_kinematics() -> None:
    assert _SESSION_ID is not None
    rally = _STORE.list_rallies(_SESSION_ID)[0]
    summary, _ = compute_pose_kinematics(
        _STORE,
        _SESSION_ID,
        start_sec=float(rally["start_sec"]),
        end_sec=float(rally["end_sec"]),
        player="near",
    )
    assert summary.num_frames > 0
    for field_name in (
        "left_knee_deg",
        "right_knee_deg",
        "left_shoulder_deg",
        "right_shoulder_deg",
        "torso_lean_deg",
        "hip_height_norm",
        "wrist_peak_height_norm",
    ):
        stat = getattr(summary, field_name)
        assert stat.count > 0, f"Expected non-zero count for {field_name}"
        assert stat.mean is not None
        assert stat.min is not None
        assert stat.max is not None


def test_live_session_contact_sheet(tmp_path: Path) -> None:
    assert _SESSION_ID is not None
    rally = _STORE.list_rallies(_SESSION_ID)[0]
    out_path = sample_player_strip(
        _STORE,
        _SESSION_ID,
        start_sec=float(rally["start_sec"]),
        end_sec=float(rally["end_sec"]),
        num_frames=4,
        crop_player="near",
        output_path=tmp_path / "smoke_strip.png",
        max_width=1280,
    )
    assert out_path.exists()
    img = cv2.imread(str(out_path))
    assert img is not None
    assert img.shape[1] <= 1280
