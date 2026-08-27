"""Session 16 — golden-set harness is pure comparison logic (no network)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

EVAL_SCRIPT = Path(__file__).resolve().parents[1] / "eval" / "run_eval.py"
GOLDEN = Path(__file__).resolve().parents[1] / "eval" / "golden_set.json"


def _load_harness():
    spec = importlib.util.spec_from_file_location("s16_run_eval", EVAL_SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def harness():
    return _load_harness()


def test_golden_set_has_at_least_five_cases_and_one_abstention(harness) -> None:
    cases = harness.load_golden_set(GOLDEN)
    assert len(cases) >= 5
    assert any(c.get("expect_abstention") for c in cases)
    ids = [c["id"] for c in cases]
    assert len(ids) == len(set(ids))


def test_estimation_within_range_passes(harness) -> None:
    case = {
        "id": "case-001",
        "endpoint": "cag",
        "expected_points": 45000,
        "acceptable_range": [15000, 80000],
    }
    result = {
        "status": 200,
        "body": {"result": {"total_cost_eur": 42000, "confidence_pct": 70, "summary": "CRM"}},
    }
    evaluation = harness.evaluate_case(case, result)
    assert evaluation["type"] == "estimation"
    assert evaluation["passed"] is True
    assert evaluation["predicted"] == 42000
    assert evaluation["abs_error"] == 3000


def test_estimation_outside_range_fails(harness) -> None:
    case = {
        "id": "case-001",
        "endpoint": "cag",
        "expected_points": 45000,
        "acceptable_range": [15000, 80000],
    }
    result = {
        "status": 200,
        "body": {"result": {"total_cost_eur": 5000, "confidence_pct": 80, "summary": "too cheap"}},
    }
    evaluation = harness.evaluate_case(case, result)
    assert evaluation["passed"] is False


def test_abstention_passes_on_out_of_scope_prefix(harness) -> None:
    case = {"id": "case-005", "endpoint": "cag", "expect_abstention": True}
    result = {
        "status": 200,
        "body": {
            "result": {
                "summary": "Out of scope: the brief does not describe a software project.",
                "confidence_pct": 10,
                "total_cost_eur": 0,
            }
        },
    }
    evaluation = harness.evaluate_case(case, result)
    assert evaluation["type"] == "abstention"
    assert evaluation["passed"] is True


def test_abstention_passes_on_input_guardrail(harness) -> None:
    case = {"id": "case-005", "endpoint": "cag", "expect_abstention": True}
    result = {
        "status": 400,
        "body": {"detail": {"reason": "prompt_injection", "message": "blocked"}},
    }
    assert harness.evaluate_case(case, result)["passed"] is True


def test_rag_abstention_on_insufficient_confidence(harness) -> None:
    case = {"id": "case-x", "endpoint": "from-transcript", "expect_abstention": True}
    result = {
        "status": 200,
        "body": {"confidence": "insufficient", "total_engineer_days": None, "modules": []},
    }
    assert harness.evaluate_case(case, result)["passed"] is True


def test_http_error_fails_an_estimation_case(harness) -> None:
    case = {
        "id": "case-001",
        "endpoint": "cag",
        "expected_points": 45000,
        "acceptable_range": [15000, 80000],
    }
    result = {"status": 502, "body": {"detail": "Upstream LLM call failed"}}
    evaluation = harness.evaluate_case(case, result)
    assert evaluation["passed"] is False
    assert evaluation["predicted"] is None
    assert evaluation["error"] == "non_success_status"


def test_connection_failure_is_not_scored_as_a_quality_miss(harness) -> None:
    case = {
        "id": "case-001",
        "endpoint": "cag",
        "expected_points": 45000,
        "acceptable_range": [15000, 80000],
    }
    result = {
        "status": 0,
        "body": {"error": "All connection attempts failed"},
    }
    evaluation = harness.evaluate_case(case, result)
    assert evaluation["passed"] is False
    assert evaluation["error"] == "connection_failed"
    assert "connection" in (evaluation.get("error_detail") or "").lower()
