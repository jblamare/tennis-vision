"""Model-agnostic multimodal LLM/VLM client interface with Google GenAI implementation."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Protocol, TypeVar

import cv2
from pydantic import BaseModel

from tennis_vision.config import Settings

T = TypeVar("T", bound=BaseModel)

_JSON_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.DOTALL | re.IGNORECASE)


class TokenUsage(BaseModel):
    """Token accounting returned by LLM/VLM calls."""

    prompt_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0

    def __add__(self, other: TokenUsage) -> TokenUsage:
        return TokenUsage(
            prompt_tokens=self.prompt_tokens + other.prompt_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            total_tokens=self.total_tokens + other.total_tokens,
        )


class MultimodalLLMClient(Protocol):
    """Provider-agnostic multimodal interface for planning and VLM inspection steps."""

    provider: str
    model: str

    def generate_text(
        self,
        prompt: str,
        *,
        images: list[Path] | None = None,
        system_instruction: str | None = None,
        temperature: float | None = None,
    ) -> tuple[str, TokenUsage]: ...

    def generate_structured(
        self,
        prompt: str,
        schema: type[T],
        *,
        images: list[Path] | None = None,
        system_instruction: str | None = None,
        temperature: float | None = None,
    ) -> tuple[T, TokenUsage]: ...


def _extract_text(response: Any) -> str:
    """Extract non-thought text parts from candidates before falling back to `.text`."""
    candidates = getattr(response, "candidates", None) or []
    parts_text: list[str] = []
    for candidate in candidates:
        content = getattr(candidate, "content", None)
        parts = getattr(content, "parts", None) or []
        for part in parts:
            if getattr(part, "thought", False):
                continue
            part_text = getattr(part, "text", None)
            if part_text:
                parts_text.append(part_text)
    if parts_text:
        return "".join(parts_text)
    return getattr(response, "text", None) or ""


def _strip_json_fences(text: str) -> str:
    match = _JSON_FENCE_RE.match(text)
    return match.group(1) if match else text


def _extract_usage(response: Any) -> TokenUsage:
    meta = getattr(response, "usage_metadata", None)
    if meta is None:
        return TokenUsage()
    prompt_toks = int(getattr(meta, "prompt_token_count", 0) or 0)
    output_toks = int(getattr(meta, "candidates_token_count", 0) or 0)
    total_toks = int(getattr(meta, "total_token_count", 0) or (prompt_toks + output_toks))
    return TokenUsage(
        prompt_tokens=prompt_toks,
        output_tokens=output_toks,
        total_tokens=total_toks,
    )


def _load_image_png_bytes(path: Path, max_width: int = 1280) -> bytes:
    """Read an image file, downscale if wider than max_width, and encode as PNG bytes."""
    img = cv2.imread(str(path))
    if img is None:
        return path.read_bytes()
    h, w = img.shape[:2]
    if w > max_width:
        scale = max_width / float(w)
        img = cv2.resize(img, (max_width, max(1, round(h * scale))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise RuntimeError(f"Failed to encode image as PNG: {path}")
    return buf.tobytes()


class GeminiMultimodalClient:
    """Google GenAI wrapper supporting text, image inputs, and Pydantic structured output."""

    provider = "gemini"

    def __init__(
        self,
        api_key: str | None = None,
        model: str = "gemini-helium",
        *,
        max_image_width: int = 1280,
        timeout_ms: int = 120_000,
        client: Any | None = None,
    ) -> None:
        self.model = model
        self.max_image_width = max_image_width
        if client is not None:
            self._client = client
        else:
            from google import genai
            from google.genai import types

            http_options = types.HttpOptions(timeout=timeout_ms)
            self._client = (
                genai.Client(api_key=api_key, http_options=http_options)
                if api_key
                else genai.Client(http_options=http_options)
            )

    def _build_contents(self, prompt: str, images: list[Path] | None) -> Any:
        if not images:
            return prompt
        from google.genai import types

        parts: list[Any] = [prompt]
        for img_path in images:
            path = Path(img_path)
            if not path.exists():
                continue
            data = _load_image_png_bytes(path, max_width=self.max_image_width)
            parts.append(types.Part.from_bytes(data=data, mime_type="image/png"))
        return parts if len(parts) > 1 else prompt

    def generate_text(
        self,
        prompt: str,
        *,
        images: list[Path] | None = None,
        system_instruction: str | None = None,
        temperature: float | None = None,
    ) -> tuple[str, TokenUsage]:
        from google.genai import types

        config = types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=temperature,
        )
        response = self._client.models.generate_content(
            model=self.model,
            contents=self._build_contents(prompt, images),
            config=config,
        )
        return _extract_text(response), _extract_usage(response)

    def generate_structured(
        self,
        prompt: str,
        schema: type[T],
        *,
        images: list[Path] | None = None,
        system_instruction: str | None = None,
        temperature: float | None = None,
    ) -> tuple[T, TokenUsage]:
        from google.genai import types

        config = types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=temperature,
            response_mime_type="application/json",
            response_schema=schema,
        )
        response = self._client.models.generate_content(
            model=self.model,
            contents=self._build_contents(prompt, images),
            config=config,
        )
        usage = _extract_usage(response)
        parsed = getattr(response, "parsed", None)
        if isinstance(parsed, schema):
            return parsed, usage
        raw_text = _strip_json_fences(_extract_text(response))
        return schema.model_validate_json(raw_text or "{}"), usage


def create_llm_clients(
    settings: Settings,
    *,
    planner_model: str | None = None,
    vlm_model: str | None = None,
) -> tuple[MultimodalLLMClient, MultimodalLLMClient]:
    """Create planner (text) and VLM (image-inspection) clients from Settings."""
    provider = settings.llm_provider.lower().strip()
    if provider == "gemini":
        api_key = (
            settings.gemini_api_key
            or os.environ.get("GEMINI_API_KEY")
            or os.environ.get("GOOGLE_API_KEY")
        )
        if not api_key:
            raise ValueError(
                "Missing Gemini API key. Set GEMINI_API_KEY (or GOOGLE_API_KEY) in .env "
                "or the environment."
            )
        p_model = planner_model or settings.gemini_model
        v_model = vlm_model or settings.vlm_model
        planner = GeminiMultimodalClient(
            api_key=api_key, model=p_model, max_image_width=settings.max_strip_width
        )
        if v_model == p_model:
            return planner, planner
        vlm = GeminiMultimodalClient(
            api_key=api_key, model=v_model, max_image_width=settings.max_strip_width
        )
        return planner, vlm

    raise ValueError(
        f"Unsupported LLM_PROVIDER: {settings.llm_provider!r}. "
        "Supported providers: 'gemini'. Extend create_llm_clients() in agent/llm.py to add more."
    )
