"""
LLM client abstraction for the Shared Execution Harness.

Provides:
- `OllamaClient`: Connects to a local Ollama server (`http://localhost:11434/v1`)
  using the OpenAI-compatible API with automatic retries for transient errors.
- `MockLLMClient`: Deterministic offline client for unit tests and dry runs.
"""

from __future__ import annotations

import json
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

from openai import APIConnectionError, APIStatusError, APITimeoutError, OpenAI

from harness.config import ModelConfig


@dataclass
class ToolCallRequest:
    """Normalized tool call returned by an LLM."""

    id: str
    name: str
    arguments: dict[str, Any]
    raw_arguments: str = ""


@dataclass
class LLMResponse:
    """Normalized response from a single LLM chat completion call."""

    content: str
    tool_calls: list[ToolCallRequest] = field(default_factory=list)
    finish_reason: str | None = None
    input_tokens: int = 0
    cached_input_tokens: int = 0
    output_tokens: int = 0
    raw_response: Any = None

    def to_assistant_message(self) -> dict[str, Any]:
        """Convert this response back into an OpenAI/Ollama assistant message dict."""
        msg: dict[str, Any] = {
            "role": "assistant",
            "content": self.content or "",
        }
        if self.tool_calls:
            msg["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.name,
                        "arguments": tc.raw_arguments
                        or json.dumps(tc.arguments, ensure_ascii=False),
                    },
                }
                for tc in self.tool_calls
            ]
        return msg


class BaseLLMClient(ABC):
    """Interface that any model provider must implement to plug into the harness."""

    def __init__(self, config: ModelConfig) -> None:
        self.config = config

    @abstractmethod
    def chat(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        tools: Sequence[dict[str, Any]] | None = None,
        timeout_seconds: float | None = None,
    ) -> LLMResponse:
        """Execute one chat completion call and return a normalized LLMResponse."""


def _parse_tool_arguments(raw_args: str | dict[str, Any] | None) -> tuple[dict[str, Any], str]:
    """Safely parse JSON tool arguments returned by a model."""
    if raw_args is None:
        return {}, "{}"
    if isinstance(raw_args, dict):
        return raw_args, json.dumps(raw_args, ensure_ascii=False)
    raw_str = str(raw_args)
    try:
        parsed = json.loads(raw_str)
        if isinstance(parsed, dict):
            return parsed, raw_str
        return {"value": parsed}, raw_str
    except json.JSONDecodeError:
        return {"_raw": raw_str}, raw_str


class OllamaClient(BaseLLMClient):
    """
    Client for Ollama models (e.g., `qwen2.5:7b`) via Ollama's OpenAI-compatible API.

    Retries transient connection/timeout/5xx errors up to `config.max_retries` times
    (matching Appendix B of the paper).
    """

    def __init__(self, config: ModelConfig | None = None) -> None:
        super().__init__(config or ModelConfig.ollama_qwen25_7b())
        self._client = OpenAI(
            base_url=self.config.base_url,
            api_key=self.config.api_key,
            max_retries=0,  # Managed explicitly below to respect task timeout
        )

    def chat(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        tools: Sequence[dict[str, Any]] | None = None,
        timeout_seconds: float | None = None,
    ) -> LLMResponse:
        effective_timeout = (
            min(self.config.request_timeout_seconds, timeout_seconds)
            if timeout_seconds is not None
            else self.config.request_timeout_seconds
        )
        if effective_timeout <= 0:
            raise TimeoutError("No remaining timeout budget for LLM call.")

        kwargs: dict[str, Any] = {
            "model": self.config.model_id,
            "messages": list(messages),
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
            "timeout": effective_timeout,
        }
        if tools:
            kwargs["tools"] = list(tools)
        if self.config.extra_body:
            kwargs["extra_body"] = dict(self.config.extra_body)

        last_exc: Exception | None = None
        attempts = max(1, self.config.max_retries)
        for attempt in range(1, attempts + 1):
            try:
                resp = self._client.chat.completions.create(**kwargs)
                return self._normalize_response(resp)
            except (APIConnectionError, APITimeoutError) as exc:
                last_exc = exc
            except APIStatusError as exc:
                # Only retry transient 429/5xx server errors
                if exc.status_code is not None and exc.status_code < 500 and exc.status_code != 429:
                    raise
                last_exc = exc

            if attempt < attempts:
                sleep_time = self.config.retry_backoff_seconds * attempt
                if timeout_seconds is not None:
                    sleep_time = min(sleep_time, max(0.0, timeout_seconds - 0.5))
                if sleep_time > 0:
                    time.sleep(sleep_time)

        assert last_exc is not None
        raise last_exc

    @staticmethod
    def _normalize_response(resp: Any) -> LLMResponse:
        choice = resp.choices[0]
        message = choice.message
        content = message.content or ""

        tool_calls: list[ToolCallRequest] = []
        if getattr(message, "tool_calls", None):
            for idx, tc in enumerate(message.tool_calls):
                args_dict, raw_args = _parse_tool_arguments(tc.function.arguments)
                tool_calls.append(
                    ToolCallRequest(
                        id=tc.id or f"call_{idx}",
                        name=tc.function.name,
                        arguments=args_dict,
                        raw_arguments=raw_args,
                    )
                )

        usage = getattr(resp, "usage", None)
        input_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
        output_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
        cached_tokens = 0
        prompt_details = getattr(usage, "prompt_tokens_details", None)
        if prompt_details is not None:
            cached_tokens = int(getattr(prompt_details, "cached_tokens", 0) or 0)

        return LLMResponse(
            content=content,
            tool_calls=tool_calls,
            finish_reason=getattr(choice, "finish_reason", None),
            input_tokens=input_tokens,
            cached_input_tokens=cached_tokens,
            output_tokens=output_tokens,
            raw_response=resp,
        )


class MockLLMClient(BaseLLMClient):
    """
    Deterministic offline LLM client for testing the harness without Ollama running.

    Accepts either a static list of `LLMResponse` objects (popped in order) or a
    callable `(messages, tools) -> LLMResponse`.
    """

    def __init__(
        self,
        responses: Sequence[LLMResponse] | Callable[..., LLMResponse],
        config: ModelConfig | None = None,
        delay_seconds: float = 0.0,
    ) -> None:
        super().__init__(config or ModelConfig(model_id="mock-qwen2.5:7b"))
        self._responses = responses
        self._index = 0
        self._delay_seconds = delay_seconds

    def chat(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        tools: Sequence[dict[str, Any]] | None = None,
        timeout_seconds: float | None = None,
    ) -> LLMResponse:
        if self._delay_seconds > 0:
            time.sleep(self._delay_seconds)
        if callable(self._responses):
            return self._responses(messages, tools)
        if not self._responses:
            return LLMResponse(content="", input_tokens=10, output_tokens=5)
        idx = min(self._index, len(self._responses) - 1)
        self._index += 1
        return self._responses[idx]
