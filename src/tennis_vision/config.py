"""Application configuration loaded from environment variables and .env."""

from __future__ import annotations

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings for tennis-vision."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    gemini_api_key: str | None = Field(default=None, alias="GEMINI_API_KEY")
    gemini_model: str = Field(default="gemini-helium", alias="GEMINI_MODEL")
    vlm_model: str = Field(default="gemini-helium", alias="VLM_MODEL")
    llm_provider: str = Field(default="gemini", alias="LLM_PROVIDER")
    models_dir: Path = Field(
        default_factory=lambda: Path.home() / ".cache" / "ultralytics" / "weights",
        alias="TENNIS_VISION_MODELS_DIR",
    )
    pose_model: str = Field(default="yolo26s-pose.pt", alias="POSE_MODEL")
    pose_imgsz: int = Field(default=960, alias="POSE_IMGSZ")
    pose_tracker: str = Field(default="botsort.yaml", alias="POSE_TRACKER")
    max_strip_width: int = Field(default=1280, alias="MAX_STRIP_WIDTH")
    max_iterations: int = Field(default=6, alias="AGENT_MAX_ITERATIONS")
    data_dir: Path = Field(default=Path("data/sessions"), alias="TENNIS_VISION_DATA_DIR")
    outputs_dir: Path = Field(default=Path("outputs"), alias="TENNIS_VISION_OUTPUTS_DIR")
    traces_dir: Path = Field(default=Path("traces"), alias="TENNIS_VISION_TRACES_DIR")


def resolve_pose_model(model: str, models_dir: Path | None = None) -> str:
    """Resolve a bare pose weights filename against the shared laptop-wide models cache."""
    model_path = Path(model).expanduser()
    if model_path.exists() or model_path.parent != Path("."):
        return str(model_path)

    if models_dir is not None:
        cache_dir = Path(models_dir).expanduser()
        candidate = cache_dir / model
        if candidate.exists():
            return str(candidate)
        try:
            cache_dir.mkdir(parents=True, exist_ok=True)
            return str(candidate)
        except OSError:
            return model

    return model


def get_settings() -> Settings:
    """Return a freshly loaded Settings instance."""
    return Settings()
