"""Clean OpenAI-compatible vLLM client supporting `GIẢI THÍCH: ... / OUTPUT: <json>` format."""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass
from typing import Any, TypeVar

import httpx
from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


class LLMError(RuntimeError):
    """Raised when the LLM endpoint fails or returns invalid structured output."""


@dataclass
class LLMSettings:
    base_url: str
    api_key: str
    model: str
    timeout_seconds: float = 180.0
    max_output_tokens: int = 1024
    enable_thinking: bool = False

    @classmethod
    def from_env(cls, model_override: str | None = None) -> "LLMSettings":
        return cls(
            base_url=os.getenv("MAS2_LLM_BASE_URL", os.getenv("LLM_BASE_URL", "http://127.0.0.1:8000/v1")).rstrip("/"),
            api_key=os.getenv("MAS2_LLM_API_KEY", os.getenv("LLM_API_KEY", "my-secret-token")),
            model=model_override or os.getenv("MAS2_LLM_MODEL", "Qwen/Qwen3.5-4B"),
            timeout_seconds=float(os.getenv("MAS2_LLM_TIMEOUT_SECONDS", "180")),
            max_output_tokens=int(os.getenv("MAS2_LLM_MAX_OUTPUT_TOKENS", "1024")),
            enable_thinking=os.getenv("MAS2_LLM_ENABLE_THINKING", "false").lower() == "true",
        )


def _extract_first_json_object(text: str) -> str:
    """Extract the first balanced JSON object `{...}` from text (ignoring optional code fences)."""
    cleaned = re.sub(r"```(?:json)?", "", text, flags=re.IGNORECASE).replace("```", "")
    start = cleaned.find("{")
    if start == -1:
        raise ValueError("No JSON object found in OUTPUT section.")
    depth = 0
    in_str = False
    escape = False
    for idx in range(start, len(cleaned)):
        ch = cleaned[idx]
        if in_str:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return cleaned[start : idx + 1]
    raise ValueError("Unbalanced JSON object in OUTPUT section.")


def parse_explained_json(raw_text: str, schema_cls: type[T]) -> tuple[T, str]:
    """Parse `GIẢI THÍCH: ... \\n OUTPUT: {...}` into `(validated_model, explanation)`."""
    text = raw_text.strip()
    out_match = re.search(r"(?:^|\n)\s*OUTPUT\s*:\s*", text, flags=re.IGNORECASE)
    if out_match:
        before = text[: out_match.start()].strip()
        after = text[out_match.end() :].strip()
        explanation = re.sub(r"^\s*GIẢI\s*THÍCH\s*:\s*", "", before, flags=re.IGNORECASE).strip()
        json_str = _extract_first_json_object(after)
    else:
        # Graceful fallback if model returned pure JSON without markers
        json_str = _extract_first_json_object(text)
        before_json = text[: text.find("{")].strip()
        explanation = re.sub(r"^\s*GIẢI\s*THÍCH\s*:\s*", "", before_json, flags=re.IGNORECASE).strip()

    parsed = schema_cls.model_validate_json(json_str)
    return parsed, explanation


class LLMGateway:
    """Thin HTTP client for OpenAI-compatible completions returning `GIẢI THÍCH` + `OUTPUT` JSON."""

    def __init__(self, settings: LLMSettings):
        self.settings = settings

    def verify_ready(self) -> None:
        headers = {"Authorization": f"Bearer {self.settings.api_key}"} if self.settings.api_key else {}
        try:
            with httpx.Client(timeout=15.0) as client:
                resp = client.get(f"{self.settings.base_url}/models", headers=headers)
                resp.raise_for_status()
                models = [m.get("id") for m in resp.json().get("data", [])]
        except Exception as exc:
            raise LLMError(f"Cannot reach vLLM at {self.settings.base_url}: {exc}") from exc
        if self.settings.model not in models:
            raise LLMError(f"Model '{self.settings.model}' not served by {self.settings.base_url}; found: {models}")

    def structured(
        self,
        role: str,
        payload: dict[str, Any],
        schema_cls: type[T],
        system_prompt: str,
    ) -> tuple[T, dict[str, Any]]:
        started = time.monotonic()
        messages: list[dict[str, str]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ]
        headers = {"Authorization": f"Bearer {self.settings.api_key}"} if self.settings.api_key else {}
        last_exc: Exception | None = None
        data: dict[str, Any] = {}
        for attempt in range(2):
            body: dict[str, Any] = {
                "model": self.settings.model,
                "messages": messages,
                "temperature": 0.6 if self.settings.enable_thinking else 0.0,
                "max_tokens": self.settings.max_output_tokens,
                "chat_template_kwargs": {"enable_thinking": self.settings.enable_thinking},
            }
            try:
                with httpx.Client(timeout=self.settings.timeout_seconds) as client:
                    resp = client.post(f"{self.settings.base_url}/chat/completions", json=body, headers=headers)
                    resp.raise_for_status()
                    data = resp.json()
                raw_content = data["choices"][0]["message"]["content"]
                parsed, explanation = parse_explained_json(raw_content, schema_cls)
                latency = time.monotonic() - started
                meta = {
                    "role": role,
                    "model": self.settings.model,
                    "explanation": explanation,
                    "latency_seconds": round(latency, 3),
                    "usage": data.get("usage", {}),
                }
                return parsed, meta
            except (httpx.HTTPError, KeyError, IndexError) as exc:
                last_exc = exc
                break
            except Exception as exc:
                last_exc = exc
                if attempt == 0 and "raw_content" in locals():
                    messages.append({"role": "assistant", "content": raw_content})
                    messages.append({
                        "role": "user",
                        "content": (
                            f"JSON ở OUTPUT không hợp lệ ({exc}). "
                            "Hãy trả lại đúng định dạng gồm dòng GIẢI THÍCH: và dòng OUTPUT: <JSON hợp lệ đầy đủ trường>."
                        ),
                    })
                    continue
                break

        latency = time.monotonic() - started
        raise LLMError(f"[{role}] completion/parse failed after {latency:.2f}s: {last_exc}") from last_exc
