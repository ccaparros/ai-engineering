"""Session 16 — in-process metrics ring (no network, no LLM)."""

from __future__ import annotations

import pytest

from app.foundation.observability import (
    accumulate_llm_usage,
    clear_metrics_ring,
    estimate_cost,
    get_request_usage,
    record_request_metrics,
    reset_request_usage,
    summarise_metrics,
)


def setup_function() -> None:
    clear_metrics_ring()
    reset_request_usage()


def test_estimate_cost_uses_the_wrapper_price_table() -> None:
    cost = estimate_cost(1_000_000, 1_000_000, model="gpt-4o-mini")
    assert cost == 0.75


def test_accumulate_usage_is_isolated_per_reset() -> None:
    accumulate_llm_usage(prompt_tokens=10, completion_tokens=5, estimated_cost_usd=0.001)
    first = get_request_usage()
    reset_request_usage()
    second = get_request_usage()
    assert first["prompt_tokens"] == 10
    assert second["prompt_tokens"] == 0
    assert second["estimated_cost_usd"] == 0.0


def test_summarise_metrics_computes_the_three_signals() -> None:
    record_request_metrics("r1", 100, 1000, 200, "200", estimated_cost=0.01)
    record_request_metrics("r2", 200, 1000, 200, "200", estimated_cost=0.02)
    record_request_metrics("r3", 400, 0, 0, "502", estimated_cost=0.0)

    summary = summarise_metrics()
    assert summary["n"] == 3
    assert summary["mean_latency_ms"] == 233.3
    assert summary["p95_latency_ms"] == 400.0
    assert summary["error_rate"] == pytest.approx(1 / 3, abs=1e-4)
    assert summary["errors"] == 1
    assert summary["mean_cost_usd"] == 0.01


def test_empty_ring_has_no_rates() -> None:
    summary = summarise_metrics()
    assert summary["n"] == 0
    assert summary["error_rate"] is None
    assert summary["mean_latency_ms"] is None
