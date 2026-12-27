"""
Configuration dataclasses for the Shared Execution Harness.

Mirrors the paper's controlled-comparison setup:
- Identical per-task shared budgets across SAS and MAS (Section 2 & Appendix A.3)
- Model inference settings and optional shadow/API pricing (Appendix A.3, Table 8)
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class BudgetConfig:
    """Shared per-task budget enforced across ALL contexts of a SAS or MAS."""

    max_model_calls: int = 30
    max_tool_calls: int = 60
    timeout_seconds: float = 300.0
    max_cost_usd: float = 5.0

    def __post_init__(self) -> None:
        if self.max_model_calls <= 0:
            raise ValueError("max_model_calls must be positive")
        if self.max_tool_calls < 0:
            raise ValueError("max_tool_calls must be non-negative")
        if self.timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        if self.max_cost_usd <= 0:
            raise ValueError("max_cost_usd must be positive")

    @classmethod
    def tier_1x(cls) -> BudgetConfig:
        """Compact 1x budget suitable for local 7B experiments."""
        return cls(
            max_model_calls=20,
            max_tool_calls=40,
            timeout_seconds=300.0,
            max_cost_usd=1.0,
        )

    @classmethod
    def tier_2x(cls) -> BudgetConfig:
        """2x compute scaling tier."""
        return cls(
            max_model_calls=40,
            max_tool_calls=80,
            timeout_seconds=600.0,
            max_cost_usd=2.0,
        )

    @classmethod
    def tier_4x(cls) -> BudgetConfig:
        """4x compute scaling tier."""
        return cls(
            max_model_calls=80,
            max_tool_calls=160,
            timeout_seconds=1200.0,
            max_cost_usd=4.0,
        )


@dataclass(frozen=True)
class ModelConfig:
    """
    Model provider and pricing configuration.

    Defaults to local Ollama serving `qwen2.5:7b` via its OpenAI-compatible API.
    For local models, actual spend is $0.00; you can optionally set shadow
    token prices (per 1M tokens) to compare SAS vs. MAS cost economics under
    realistic API pricing (e.g., cached input at 0.1x input price).
    """

    model_id: str = "qwen2.5:7b"
    base_url: str = "http://localhost:11434/v1"
    api_key: str = "ollama"
    temperature: float = 0.0
    max_tokens: int = 2048
    request_timeout_seconds: float = 120.0
    max_retries: int = 3
    retry_backoff_seconds: float = 1.5

    # Token pricing in USD per 1,000,000 tokens
    input_cost_per_1m: float = 0.0
    cached_input_cost_per_1m: float = 0.0
    output_cost_per_1m: float = 0.0

    extra_body: dict = field(default_factory=dict)

    def estimate_cost_usd(
        self,
        input_tokens: int,
        output_tokens: int,
        cached_input_tokens: int = 0,
    ) -> float:
        """Compute USD cost for a single model call."""
        uncached_input = max(0, input_tokens - cached_input_tokens)
        cost = (
            (uncached_input / 1_000_000.0) * self.input_cost_per_1m
            + (cached_input_tokens / 1_000_000.0) * self.cached_input_cost_per_1m
            + (output_tokens / 1_000_000.0) * self.output_cost_per_1m
        )
        return cost

    @classmethod
    def ollama_qwen25_7b(
        cls,
        *,
        temperature: float = 0.0,
        max_tokens: int = 2048,
        shadow_pricing: bool = False,
    ) -> ModelConfig:
        """
        Convenience constructor for local Ollama `qwen2.5:7b`.
        If `shadow_pricing=True`, applies Qwen3-235B-style token rates ($0.22/$0.88 per 1M)
        so cost comparisons and `max_cost_usd` caps can be studied locally.
        """
        if shadow_pricing:
            return cls(
                model_id="qwen2.5:7b",
                temperature=temperature,
                max_tokens=max_tokens,
                input_cost_per_1m=0.22,
                cached_input_cost_per_1m=0.022,
                output_cost_per_1m=0.88,
            )
        return cls(
            model_id="qwen2.5:7b",
            temperature=temperature,
            max_tokens=max_tokens,
        )
