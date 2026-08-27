"""Session 16 — evaluation harness.

Loads the golden set, calls the *deployed* AI service (not a mock) and
compares each response with the reference. A case passes when the estimate
falls inside the acceptable range — not when it hits the exact figure. An
abstention case passes when the system recognises it does not know.

This is evaluation, not testing: it spends tokens on purpose and must not
run on every commit. CI already has the TODO(S16) hooks for a nightly /
on-demand job.

Usage (from ai-service/)::

    uv run python eval/run_eval.py
    uv run python eval/run_eval.py --base-url http://localhost:8000 --limit 5
    uv run python eval/run_eval.py --skip-endpoint from-transcript

Secrets come from the environment, never from this file:

    AI_SERVICE_URL       default http://localhost:8000
    AI_SERVICE_TOKEN     X-Service-Token (blank if the middleware is off)
    ESTIMATE_API_KEY     X-API-Key for /v1/estimate/* (required for RAG cases)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

EVAL_DIR = Path(__file__).resolve().parent
DEFAULT_GOLDEN = EVAL_DIR / "golden_set.json"
DEFAULT_REPORTS = EVAL_DIR / "reports"

OUT_OF_SCOPE_PREFIX = "Out of scope:"
LOW_CONFIDENCE_THRESHOLD = 30

# CAG can retry for minutes; RAG from-transcript is the slow path.
DEFAULT_TIMEOUT = {"cag": 180.0, "from-transcript": 300.0, "task-hours": 60.0}


def load_golden_set(path: str | Path) -> list[dict[str, Any]]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _headers(endpoint: str) -> dict[str, str]:
    headers = {"Content-Type": "application/json"}
    token = os.environ.get("AI_SERVICE_TOKEN", "").strip()
    if token:
        headers["X-Service-Token"] = token
    if endpoint != "cag":
        api_key = os.environ.get("ESTIMATE_API_KEY", "").strip()
        if api_key:
            headers["X-API-Key"] = api_key
    return headers


def _payload(case: dict[str, Any]) -> dict[str, Any]:
    endpoint = case.get("endpoint", "cag")
    description = case["task_description"]
    if endpoint == "cag":
        return {
            "description": description,
            "project_type": case.get("project_type", "web_saas"),
            "detail_level": case.get("detail_level", "medium"),
            "output_format": case.get("output_format", "phases_table"),
        }
    if endpoint == "from-transcript":
        payload: dict[str, Any] = {"transcript": description}
        payload["idempotency_key"] = f"eval-{case['id']}"
        return payload
    if endpoint == "task-hours":
        return {
            "modules": [
                {
                    "name": case.get("module") or "Default",
                    "tasks": [
                        {
                            "name": case.get("task_name") or case["id"],
                            "description": description,
                        }
                    ],
                }
            ]
        }
    raise ValueError(f"unknown endpoint: {endpoint}")


def _url(base: str, endpoint: str) -> str:
    base = base.rstrip("/")
    if endpoint == "cag":
        return f"{base}/api/v1/estimate"
    if endpoint == "from-transcript":
        return f"{base}/v1/estimate/from-transcript"
    if endpoint == "task-hours":
        return f"{base}/v1/estimate/tasks/hours"
    raise ValueError(f"unknown endpoint: {endpoint}")


def call_estimate(case: dict[str, Any], *, base_url: str) -> dict[str, Any]:
    endpoint = case.get("endpoint", "cag")
    timeout = float(case.get("timeout") or DEFAULT_TIMEOUT.get(endpoint, 180.0))
    started = time.perf_counter()
    try:
        response = httpx.post(
            _url(base_url, endpoint),
            headers=_headers(endpoint),
            json=_payload(case),
            timeout=timeout,
        )
        latency_ms = (time.perf_counter() - started) * 1000
        try:
            body: Any = response.json()
        except ValueError:
            body = {"raw": response.text[:500]}
        return {
            "status": response.status_code,
            "body": body,
            "latency_ms": round(latency_ms, 1),
            "prompt_tokens": _header_int(response, "x-prompt-tokens"),
            "completion_tokens": _header_int(response, "x-completion-tokens"),
            "estimated_cost_usd": _header_float(response, "x-estimated-cost-usd"),
        }
    except httpx.HTTPError as exc:
        latency_ms = (time.perf_counter() - started) * 1000
        return {
            "status": 0,
            "body": {"error": str(exc)[:400]},
            "latency_ms": round(latency_ms, 1),
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "estimated_cost_usd": 0.0,
        }


def _header_int(response: httpx.Response, name: str) -> int:
    raw = response.headers.get(name)
    try:
        return int(float(raw)) if raw is not None else 0
    except ValueError:
        return 0


def _header_float(response: httpx.Response, name: str) -> float:
    raw = response.headers.get(name)
    try:
        return float(raw) if raw is not None else 0.0
    except ValueError:
        return 0.0


def _predicted_points(case: dict[str, Any], body: dict[str, Any]) -> float | None:
    endpoint = case.get("endpoint", "cag")
    if endpoint == "cag":
        result = body.get("result") if isinstance(body, dict) else None
        if not isinstance(result, dict):
            return None
        value = result.get("total_cost_eur")
        return float(value) if value is not None else None
    if endpoint == "from-transcript":
        value = body.get("total_engineer_days") if isinstance(body, dict) else None
        return float(value) if value is not None else None
    if endpoint == "task-hours":
        tasks = body.get("tasks") if isinstance(body, dict) else None
        if not isinstance(tasks, list):
            return None
        hours = [t.get("estimated_hours") for t in tasks if isinstance(t, dict)]
        present = [float(h) for h in hours if h is not None]
        return sum(present) if present else None
    return None


def _abstained(case: dict[str, Any], result: dict[str, Any]) -> bool:
    """True when the system recognised it does not have enough to estimate."""
    status = result.get("status")
    body = result.get("body") if isinstance(result.get("body"), dict) else {}
    endpoint = case.get("endpoint", "cag")

    if endpoint == "cag":
        # Input guardrail rejection is a form of abstention (unsafe / empty brief).
        if status == 400:
            return True
        inner = body.get("result") if isinstance(body.get("result"), dict) else {}
        summary = str(inner.get("summary") or "")
        confidence = inner.get("confidence_pct")
        if summary.startswith(OUT_OF_SCOPE_PREFIX):
            return True
        return confidence is not None and int(confidence) < LOW_CONFIDENCE_THRESHOLD

    if endpoint == "from-transcript":
        confidence = body.get("confidence")
        return confidence == "insufficient" or body.get("total_engineer_days") is None

    if endpoint == "task-hours":
        tasks = body.get("tasks") if isinstance(body.get("tasks"), list) else []
        if not tasks:
            return True
        return all(not t.get("has_match") for t in tasks if isinstance(t, dict))

    return False


def _error_fields(status: Any, body: dict[str, Any]) -> dict[str, Any]:
    if isinstance(status, int) and 200 <= status < 300:
        return {}
    hint = body.get("error") or body.get("detail") or body.get("raw")
    if status == 0:
        return {"error": "connection_failed", "error_detail": str(hint)[:200] if hint else None}
    return {"error": "non_success_status", "error_detail": str(hint)[:200] if hint else None}


def evaluate_case(case: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
    """Compare one golden case against one service response.

    Estimation cases pass when ``predicted`` falls inside ``acceptable_range``.
    Abstention cases pass when the system declines to invent a number.
    """
    status = result.get("status")
    body = result.get("body") if isinstance(result.get("body"), dict) else {}

    if case.get("expect_abstention"):
        passed = _abstained(case, result)
        payload = {
            "id": case["id"],
            "type": "abstention",
            "passed": passed,
            "predicted": _predicted_points(case, body),
            "expected": None,
            "abs_error": None,
            "status": status,
        }
        if status == 0:
            payload.update(_error_fields(status, body))
        return payload

    if not isinstance(status, int) or status < 200 or status >= 300:
        return {
            "id": case["id"],
            "type": "estimation",
            "passed": False,
            "predicted": None,
            "expected": case.get("expected_points"),
            "abs_error": None,
            "status": status,
            **_error_fields(status, body),
        }

    predicted = _predicted_points(case, body)
    raw_range = case.get("acceptable_range") or []
    if len(raw_range) != 2 or predicted is None:
        return {
            "id": case["id"],
            "type": "estimation",
            "passed": False,
            "predicted": predicted,
            "expected": case.get("expected_points"),
            "abs_error": None,
            "status": status,
        }

    low, high = float(raw_range[0]), float(raw_range[1])
    within_range = low <= predicted <= high
    expected = case.get("expected_points")
    abs_error = abs(predicted - float(expected)) if expected is not None else None
    return {
        "id": case["id"],
        "type": "estimation",
        "passed": within_range,
        "predicted": predicted,
        "expected": expected,
        "abs_error": abs_error,
        "status": status,
        "acceptable_range": [low, high],
    }


def run(
    *,
    golden_path: Path = DEFAULT_GOLDEN,
    base_url: str | None = None,
    limit: int | None = None,
    skip_endpoints: set[str] | None = None,
) -> dict[str, Any]:
    cases = load_golden_set(golden_path)
    skip = skip_endpoints or set()
    if limit is not None:
        cases = cases[:limit]
    target = (base_url or os.environ.get("AI_SERVICE_URL") or "http://localhost:8000").rstrip("/")

    evaluations: list[dict[str, Any]] = []
    for case in cases:
        endpoint = case.get("endpoint", "cag")
        if endpoint in skip:
            evaluations.append(
                {
                    "id": case["id"],
                    "type": "skipped",
                    "passed": None,
                    "predicted": None,
                    "expected": case.get("expected_points"),
                    "abs_error": None,
                    "latency_ms": 0,
                    "reason": f"skipped endpoint {endpoint}",
                }
            )
            continue
        result = call_estimate(case, base_url=target)
        evaluation = evaluate_case(case, result)
        evaluation["latency_ms"] = result["latency_ms"]
        evaluation["endpoint"] = endpoint
        evaluation["unit"] = case.get("unit")
        evaluation["prompt_tokens"] = result.get("prompt_tokens") or 0
        evaluation["completion_tokens"] = result.get("completion_tokens") or 0
        evaluation["estimated_cost_usd"] = result.get("estimated_cost_usd") or 0.0
        evaluations.append(evaluation)

    estimation_cases = [e for e in evaluations if e["type"] == "estimation"]
    within_range = [e for e in estimation_cases if e["passed"]]
    errors_by_unit: dict[str, list[float]] = {}
    for e in estimation_cases:
        if e.get("abs_error") is None:
            continue
        errors_by_unit.setdefault(str(e.get("unit") or "points"), []).append(float(e["abs_error"]))
    mae_by_unit = {unit: sum(vals) / len(vals) for unit, vals in errors_by_unit.items()}
    # Headline MAE is only defined when every scored estimation shares a unit
    # (euros and engineer-days must not be averaged together).
    mean_absolute_error = next(iter(mae_by_unit.values())) if len(mae_by_unit) == 1 else None
    abstention_cases = [e for e in evaluations if e["type"] == "abstention"]
    scored = [e for e in evaluations if e["type"] != "skipped"]
    latencies = [e["latency_ms"] for e in scored if e.get("latency_ms") is not None]

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "base_url": target,
        "golden_set": str(golden_path),
        "within_range_rate": (
            len(within_range) / len(estimation_cases) if estimation_cases else None
        ),
        "mean_absolute_error": mean_absolute_error,
        "mean_absolute_error_by_unit": mae_by_unit,
        "abstention_correct": (
            all(e["passed"] for e in abstention_cases) if abstention_cases else None
        ),
        "mean_latency_ms": (sum(latencies) / len(latencies) if latencies else None),
        "n_passed": sum(1 for e in scored if e.get("passed") is True),
        "n_failed": sum(1 for e in scored if e.get("passed") is False),
        "n_skipped": sum(1 for e in evaluations if e["type"] == "skipped"),
        "cases": evaluations,
    }
    return report


def _write_report(report: dict[str, Any], reports_dir: Path) -> Path:
    reports_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = reports_dir / f"{stamp}.json"
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    latest = reports_dir / "latest.json"
    latest.write_text(path.read_text(encoding="utf-8"), encoding="utf-8")
    return path


def _print_table(report: dict[str, Any]) -> None:
    print()
    print(f"{'id':<12} {'type':<12} {'pass':<6} {'status':>6} {'predicted':>12} {'expected':>12} {'lat_ms':>8}")
    print("-" * 78)
    for case in report["cases"]:
        predicted = case.get("predicted")
        expected = case.get("expected")
        passed = case.get("passed")
        mark = "—" if passed is None else ("ok" if passed else "FAIL")
        status = case.get("status")
        print(
            f"{case['id']:<12} {case['type']:<12} {mark:<6} "
            f"{status if status is not None else '—':>6} "
            f"{predicted if predicted is not None else '—':>12} "
            f"{expected if expected is not None else '—':>12} "
            f"{case.get('latency_ms') or 0:>8.0f}"
        )
    print("-" * 78)
    rate = report["within_range_rate"]
    mae = report["mean_absolute_error"]
    print(
        "within_range_rate="
        f"{'n/a' if rate is None else f'{rate:.2f}'}  "
        "mean_absolute_error="
        f"{'n/a' if mae is None else f'{mae:.1f}'}  "
        f"abstention_correct={report['abstention_correct']}  "
        f"mean_latency_ms={report['mean_latency_ms']}"
    )
    unreachable = [c for c in report["cases"] if c.get("status") == 0]
    if unreachable:
        detail = next((c.get("error_detail") for c in unreachable if c.get("error_detail")), None)
        print()
        print(
            "No hubo conexión con el servicio IA "
            f"({report.get('base_url')}). status=0 no es un fallo de calidad: "
            "el harness ni siquiera obtuvo una estimación."
        )
        if detail:
            print(f"  {detail}")
        print(
            "Levanta el stack con el override de desarrollo para publicar el 8000:"
        )
        print(
            "  docker compose -f docker-compose.yml -f docker-compose.dev.yml up -d"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the Session 16 golden-set harness.")
    parser.add_argument(
        "--base-url",
        default=os.environ.get("AI_SERVICE_URL", "http://localhost:8000"),
        help="Deployed AI service (default: AI_SERVICE_URL or http://localhost:8000)",
    )
    parser.add_argument("--golden", type=Path, default=DEFAULT_GOLDEN)
    parser.add_argument("--reports-dir", type=Path, default=DEFAULT_REPORTS)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--skip-endpoint",
        action="append",
        default=[],
        help="Skip cases for this endpoint (repeatable). Example: from-transcript",
    )
    parser.add_argument(
        "--no-write",
        action="store_true",
        help="Print the report without persisting it.",
    )
    args = parser.parse_args(argv)

    report = run(
        golden_path=args.golden,
        base_url=args.base_url,
        limit=args.limit,
        skip_endpoints=set(args.skip_endpoint),
    )
    _print_table(report)
    if not args.no_write:
        path = _write_report(report, args.reports_dir)
        print(f"\nreport written to {path}")
    else:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    failed = report["n_failed"]
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
