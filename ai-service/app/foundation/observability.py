"""Request-level metrics for production monitoring (Session 16).

The golden set measures quality when *you* launch an evaluation. These signals
measure what happens in production all the time: latency, token spend / cost,
and error rate. They are plumbing, not an AI architecture — every estimate
path (CAG, RAG, graph) funnels through the same recorder.

Design notes:

* A missing Logfire token is a no-op for export, never a startup failure.
  Structured logs still fire so a local dashboard can read them.
* Token counts are accumulated on a ``ContextVar`` so concurrent requests
  on the same event loop do not leak into each other. The HTTP middleware
  resets the accumulator at the start of every request and reads it at the end.
* ``/health`` never calls this module. A probe that billed the model 2 880
  times a day would be a self-inflicted outage; quality of the model is this
  dashboard's job, not the healthcheck's.
"""

from __future__ import annotations

import threading
from collections import deque
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any

import structlog

log = structlog.get_logger()

# How many recent estimate requests the in-process dashboard can show.
# Process-local on purpose: a replica restart empties it. Logfire is the
# durable store; this ring is the self-contained panel.
_RING_MAX = 500

_usage: ContextVar["_TokenUsage | None"] = ContextVar("estimate_token_usage", default=None)

_ring_lock = threading.Lock()
_ring: deque[dict[str, Any]] = deque(maxlen=_RING_MAX)

_litellm_callback_bound = False


@dataclass
class _TokenUsage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    estimated_cost_usd: float = 0.0
    model: str | None = None
    calls: int = 0


def reset_request_usage() -> None:
    """Start a fresh accumulator for the current request."""
    _usage.set(_TokenUsage())


def accumulate_llm_usage(
    *,
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    estimated_cost_usd: float = 0.0,
    model: str | None = None,
) -> None:
    """Add one LLM (or embedding) call's usage onto the current request.

    Safe to call from outside a request (tests, CLI): the accumulator is
    created on first use and simply discarded if no middleware reads it.
    """
    current = _usage.get()
    if current is None:
        current = _TokenUsage()
        _usage.set(current)
    current.prompt_tokens += int(prompt_tokens or 0)
    current.completion_tokens += int(completion_tokens or 0)
    current.estimated_cost_usd = round(
        current.estimated_cost_usd + float(estimated_cost_usd or 0.0), 6
    )
    current.calls += 1
    if model:
        current.model = model


def get_request_usage() -> dict[str, Any]:
    """Snapshot the current request's accumulated usage."""
    current = _usage.get() or _TokenUsage()
    return {
        "prompt_tokens": current.prompt_tokens,
        "completion_tokens": current.completion_tokens,
        "estimated_cost_usd": current.estimated_cost_usd,
        "model": current.model,
        "llm_calls": current.calls,
    }


def estimate_cost(prompt_tokens: int, completion_tokens: int, model: str | None = None) -> float:
    """USD cost from token counts. Lazy-imports the wrapper's price table so
    this module does not create an import cycle at load time."""
    from app.foundation.llm.wrapper import _estimate_cost

    return _estimate_cost(model or "gpt-4o-mini", prompt_tokens, completion_tokens)


def record_request_metrics(
    request_id: str,
    latency_ms: float,
    prompt_tokens: int,
    completion_tokens: int,
    status: str,
    *,
    path: str | None = None,
    estimated_cost: float | None = None,
    model: str | None = None,
) -> dict[str, Any]:
    """Emit one ``estimate_request`` signal and keep it in the in-process ring.

    Cost is derived from token counts and the provider's price per token when
    the caller does not pass an already-computed figure.
    """
    if estimated_cost is None:
        estimated_cost = estimate_cost(prompt_tokens, completion_tokens, model)

    event: dict[str, Any] = {
        "request_id": request_id,
        "latency_ms": round(float(latency_ms), 1),
        "prompt_tokens": int(prompt_tokens or 0),
        "completion_tokens": int(completion_tokens or 0),
        "estimated_cost": round(float(estimated_cost), 6),
        "status": str(status),
        "path": path,
        "model": model,
    }

    log.info("estimate_request", **{k: v for k, v in event.items() if v is not None})

    try:
        import logfire

        logfire.info("estimate_request", **{k: v for k, v in event.items() if v is not None})
    except Exception:  # noqa: BLE001 — observability must never break a request
        pass

    with _ring_lock:
        _ring.append(event)
    return event


def recent_metrics() -> list[dict[str, Any]]:
    """Copy of the in-process ring, oldest first."""
    with _ring_lock:
        return list(_ring)


def summarise_metrics(events: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """Aggregate the three dashboard signals: latency, cost, error rate."""
    rows = events if events is not None else recent_metrics()
    if not rows:
        return {
            "n": 0,
            "mean_latency_ms": None,
            "p95_latency_ms": None,
            "mean_cost_usd": None,
            "error_rate": None,
        }

    latencies = sorted(float(r["latency_ms"]) for r in rows)
    costs = [float(r.get("estimated_cost") or 0.0) for r in rows]
    errors = sum(1 for r in rows if not str(r.get("status", "")).startswith("2"))
    p95_index = min(len(latencies) - 1, max(0, int(round(0.95 * (len(latencies) - 1)))))

    return {
        "n": len(rows),
        "mean_latency_ms": round(sum(latencies) / len(latencies), 1),
        "p95_latency_ms": round(latencies[p95_index], 1),
        "mean_cost_usd": round(sum(costs) / len(costs), 6),
        "error_rate": round(errors / len(rows), 4),
        "errors": errors,
    }


def bind_litellm_usage_callback() -> None:
    """Capture token usage from every LiteLLM completion onto the request
    accumulator. Instructor's structured calls go through ``litellm.completion``
    too, so this is the one seam that covers CAG and RAG without touching
    every caller of ``complete_structured``.

    Idempotent: binding twice would double-count.
    """
    global _litellm_callback_bound
    if _litellm_callback_bound:
        return
    try:
        import litellm
    except Exception:  # noqa: BLE001
        return

    def _on_success(
        kwargs: dict[str, Any],
        completion_response: Any,
        start_time: Any,
        end_time: Any,
    ) -> None:
        usage = _extract_usage(completion_response)
        if usage is None:
            return
        prompt, completion = usage
        model = str(kwargs.get("model") or "")
        cost = kwargs.get("response_cost")
        if cost is None:
            cost = estimate_cost(prompt, completion, model or None)
        accumulate_llm_usage(
            prompt_tokens=prompt,
            completion_tokens=completion,
            estimated_cost_usd=float(cost or 0.0),
            model=model or None,
        )

    existing = list(getattr(litellm, "success_callback", []) or [])
    existing.append(_on_success)
    litellm.success_callback = existing
    _litellm_callback_bound = True


def _extract_usage(completion_response: Any) -> tuple[int, int] | None:
    usage = getattr(completion_response, "usage", None)
    if usage is None and isinstance(completion_response, dict):
        usage = completion_response.get("usage")
    if usage is None:
        return None
    if isinstance(usage, dict):
        prompt = int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
        completion = int(usage.get("completion_tokens") or usage.get("output_tokens") or 0)
    else:
        prompt = int(getattr(usage, "prompt_tokens", 0) or 0)
        completion = int(getattr(usage, "completion_tokens", 0) or 0)
    return prompt, completion


def clear_metrics_ring() -> None:
    """Test helper: empty the in-process ring."""
    with _ring_lock:
        _ring.clear()
