"""Clean OpenAI-compatible vLLM client with JSON Schema structured output."""

from __future__ import annotations

import json
import os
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


def _inline_refs(schema: dict[str, Any]) -> dict[str, Any]:
    """Flatten Pydantic $defs/$ref so vLLM/XGrammar accepts the JSON schema cleanly."""
    defs = schema.get("$defs", {})

    def resolve(node: Any) -> Any:
        if isinstance(node, list):
            return [resolve(item) for item in node]
        if not isinstance(node, dict):
            return node
        if "$ref" in node:
            ref_name = node["$ref"].rsplit("/", 1)[-1]
            merged = {**defs[ref_name], **{k: v for k, v in node.items() if k != "$ref"}}
            return resolve(merged)
        return {k: resolve(v) for k, v in node.items() if k != "$defs"}

    return resolve(schema)


class LLMGateway:
    """Thin HTTP client for OpenAI-compatible structured JSON completions."""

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
        json_schema = _inline_refs(schema_cls.model_json_schema())
        body: dict[str, Any] = {
            "model": self.settings.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
            ],
            "temperature": 0.6 if self.settings.enable_thinking else 0.0,
            "max_tokens": self.settings.max_output_tokens,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": f"mas2_{role}",
                    "schema": json_schema,
                },
            },
            "chat_template_kwargs": {"enable_thinking": self.settings.enable_thinking},
        }
        headers = {"Authorization": f"Bearer {self.settings.api_key}"} if self.settings.api_key else {}
        try:
            with httpx.Client(timeout=self.settings.timeout_seconds) as client:
                resp = client.post(f"{self.settings.base_url}/chat/completions", json=body, headers=headers)
                resp.raise_for_status()
                data = resp.json()
            raw_content = data["choices"][0]["message"]["content"]
            parsed = schema_cls.model_validate_json(raw_content)
        except Exception as exc:
            latency = time.monotonic() - started
            raise LLMError(f"[{role}] structured call failed after {latency:.2f}s: {exc}") from exc

        latency = time.monotonic() - started
        meta = {
            "role": role,
            "model": self.settings.model,
            "latency_seconds": round(latency, 3),
            "usage": data.get("usage", {}),
        }
        return parsed, meta
