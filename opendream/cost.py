"""Token estimation and exact cost accounting ($/task vs Supermemory Learner-1)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

# Published API prices (USD per 1M tokens). Self-hosted open-weight models cost $0.00.
MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    # (input_usd_per_1m, output_usd_per_1m)
    "self-hosted": (0.0, 0.0),
    "dreamer-1-local": (0.0, 0.0),
    "qwen2.5-7b-api": (0.05, 0.10),
    "qwen3-4b-api": (0.04, 0.08),
    "gpt-4o-mini": (0.15, 0.60),
    "claude-haiku-4-5": (0.80, 4.00),
    "claude-sonnet-5-5": (3.00, 15.00),
    "claude-sonnet-5-5-low": (3.00, 15.00),
    "claude-sonnet-5-5-medium": (3.00, 15.00),
    "claude-sonnet-5-5-high": (3.00, 15.00),
    "claude-opus-5-5-low": (15.00, 75.00),
    "gemini-2.5-flash": (0.15, 0.60),
}


def estimate_tokens(text: str) -> int:
    """Fast deterministic token approximation (~4 chars/token for English)."""
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


@dataclass
class TokenBucket:
    input_tokens: int = 0
    output_tokens: int = 0
    cached_input_tokens: int = 0
    calls: int = 0

    def add(self, input_tokens: int, output_tokens: int, cached_input_tokens: int = 0) -> None:
        self.input_tokens += input_tokens
        self.output_tokens += output_tokens
        self.cached_input_tokens += cached_input_tokens
        self.calls += 1

    def cost_usd(self, model: str, self_hosted: bool = False) -> float:
        if self_hosted:
            return 0.0
        inp_rate, out_rate = _lookup_rate(model)
        billable_inp = max(0, self.input_tokens - self.cached_input_tokens)
        cached_cost = (self.cached_input_tokens / 1_000_000) * (inp_rate * 0.1)
        return (
            (billable_inp / 1_000_000) * inp_rate
            + cached_cost
            + (self.output_tokens / 1_000_000) * out_rate
        )


def _lookup_rate(model: str) -> tuple[float, float]:
    m = model.lower()
    if m in MODEL_PRICING_PER_1M:
        return MODEL_PRICING_PER_1M[m]
    for key, rate in MODEL_PRICING_PER_1M.items():
        if key in m:
            return rate
    # Unknown open-weight / vLLM model: default to cheap API hosting rate for cloud comparison
    return (0.05, 0.10)


@dataclass
class CostTracker:
    """Tracks write (extraction + dreaming), read (retrieval), and answer costs separately."""

    writer_model: str = "dreamer-1-local"
    dreamer_model: str = "dreamer-1-local"
    answer_model: str = "claude-sonnet-5-5"
    judge_model: str = "gpt-4o-mini"

    write_bucket: TokenBucket = field(default_factory=TokenBucket)
    dream_bucket: TokenBucket = field(default_factory=TokenBucket)
    answer_bucket: TokenBucket = field(default_factory=TokenBucket)
    judge_bucket: TokenBucket = field(default_factory=TokenBucket)

    gate_skipped_turns: int = 0
    gate_total_turns: int = 0
    total_retrieved_tokens: int = 0
    num_questions: int = 0

    def summary(self, writer_self_hosted: bool = False) -> dict:
        n_q = max(1, self.num_questions)
        w_cloud = self.write_bucket.cost_usd(self.writer_model, self_hosted=writer_self_hosted)
        d_cloud = self.dream_bucket.cost_usd(self.dreamer_model, self_hosted=writer_self_hosted)
        a_cost = self.answer_bucket.cost_usd(self.answer_model, self_hosted=False)
        total_cost = w_cloud + d_cloud + a_cost
        return {
            "num_questions": self.num_questions,
            "write_input_tokens": self.write_bucket.input_tokens,
            "write_output_tokens": self.write_bucket.output_tokens,
            "write_calls": self.write_bucket.calls,
            "dream_input_tokens": self.dream_bucket.input_tokens,
            "dream_output_tokens": self.dream_bucket.output_tokens,
            "dream_calls": self.dream_bucket.calls,
            "answer_input_tokens": self.answer_bucket.input_tokens,
            "answer_output_tokens": self.answer_bucket.output_tokens,
            "answer_calls": self.answer_bucket.calls,
            "avg_retrieved_tokens_per_q": round(self.total_retrieved_tokens / n_q, 1),
            "avg_write_output_tokens_per_call": round(
                self.write_bucket.output_tokens / max(1, self.write_bucket.calls), 1
            ),
            "gate_skip_rate": round(
                self.gate_skipped_turns / max(1, self.gate_total_turns), 3
            ),
            "write_cost_usd_total": round(w_cloud + d_cloud, 5),
            "answer_cost_usd_total": round(a_cost, 5),
            "total_cost_usd": round(total_cost, 5),
            "cost_per_task_usd": round(total_cost / n_q, 5),
            "write_cost_per_task_usd": round((w_cloud + d_cloud) / n_q, 5),
            "answer_cost_per_task_usd": round(a_cost / n_q, 5),
            "self_hosted_write_cost_usd": 0.0,
        }
