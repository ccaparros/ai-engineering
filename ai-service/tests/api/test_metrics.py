"""Session 16 — metrics middleware and dashboard (LLM-free)."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.dependencies import get_estimation_service
from app.foundation.observability import clear_metrics_ring, recent_metrics
from app.main import app
from app.domain.schemas.estimation import EstimationRequest, EstimationResponse, EstimationResult


def _canned_result() -> EstimationResult:
    return EstimationResult(
        summary="Mid-sized B2B SaaS for equipment loans across teams.",
        total_duration_weeks=8,
        total_cost_eur=30_000,
        confidence_pct=70,
        phases=[
            {
                "name": "Discovery",
                "duration_weeks": 1,
                "cost_eur": 5_000,
                "summary": "Workshops, scoping and tech spike.",
            },
            {
                "name": "Implementation",
                "duration_weeks": 6,
                "cost_eur": 20_000,
                "summary": "Build the core SaaS features.",
            },
            {
                "name": "QA + launch",
                "duration_weeks": 1,
                "cost_eur": 5_000,
                "summary": "Test pass and production rollout.",
            },
        ],
    )


class FakeEstimationService:
    def estimate(self, request: EstimationRequest) -> EstimationResponse:
        return EstimationResponse(result=_canned_result(), prompt_version="v1", cached=False)


@pytest.fixture
def client() -> TestClient:
    clear_metrics_ring()
    fake = FakeEstimationService()
    app.dependency_overrides[get_estimation_service] = lambda: fake
    try:
        yield TestClient(app)
    finally:
        app.dependency_overrides.pop(get_estimation_service, None)
        clear_metrics_ring()


def test_estimate_request_records_latency_headers_and_ring(client: TestClient) -> None:
    payload = {
        "description": "Build a B2B CRM with contacts, a deal pipeline and reporting.",
        "project_type": "web_saas",
        "detail_level": "medium",
        "output_format": "phases_table",
    }
    response = client.post("/api/v1/estimate", json=payload)

    assert response.status_code == 200
    assert "X-Latency-Ms" in response.headers
    assert "X-Estimated-Cost-Usd" in response.headers
    events = recent_metrics()
    assert len(events) == 1
    assert events[0]["status"] == "200"
    assert events[0]["path"] == "/api/v1/estimate"
    assert events[0]["latency_ms"] >= 0


def test_health_is_not_recorded_as_an_estimate_request(client: TestClient) -> None:
    """The healthcheck must not look like model traffic — and must not call the LLM."""
    response = client.get("/health")
    assert response.status_code == 200
    assert recent_metrics() == []
    assert "X-Estimated-Cost-Usd" not in response.headers


def test_metrics_summary_and_dashboard_do_not_call_the_model(client: TestClient) -> None:
    summary = client.get("/api/v1/metrics/summary")
    dashboard = client.get("/api/v1/metrics/dashboard")
    assert summary.status_code == 200
    assert dashboard.status_code == 200
    assert "text/html" in dashboard.headers["content-type"]
    assert "Latencia" in dashboard.text
    assert recent_metrics() == []
