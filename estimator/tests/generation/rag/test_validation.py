"""Unit tests for post-generation validation (Session 9 + 11)."""

from __future__ import annotations

import pytest

from app.generation.rag.schemas import (
    Estimate,
    RetrievedChunk,
    SourceCitation,
    SourceReference,
    TaskItem,
    WorkModule,
)
from app.generation.rag.validation import (
    check_coherence,
    validate_citations,
    verify_citations,
)


def _chunk(chunk_id: int, *, budget_id: str = "BUD-2024-001") -> RetrievedChunk:
    return RetrievedChunk(
        id=chunk_id,
        content="Component: Auth\nEstimated hours: 120",
        sector="finance",
        project_year=2024,
        chunk_type="budget_component",
        distance=0.3,
        budget_id=budget_id,
    )


def _ref(chunk_id: int, *, doc_id: str = "BUD-2024-001", evidence: str = "Estimated hours: 120"):
    return SourceReference(chunk_id=str(chunk_id), document_id=doc_id, evidence=evidence)


def _task(
    *,
    name: str = "Auth",
    days: int = 20,
    grounded: bool = True,
    sources: list[SourceReference] | None = None,
) -> TaskItem:
    return TaskItem(
        name=name,
        engineer_days=days if grounded else 0,
        rationale="Derived from historical budgets." if grounded else "Insufficient source data.",
        grounded=grounded,
        sources=sources or ([_ref(1)] if grounded else []),
    )


def _estimate(
    *,
    source_ids: list[int],
    task: TaskItem | None = None,
    confidence: str = "high",
) -> Estimate:
    return Estimate(
        total_engineer_days=20,
        duration_weeks=4,
        modules=[
            WorkModule(
                name="Authentication",
                tasks=[task or _task(sources=[_ref(source_ids[0])] if source_ids else [_ref(1)])],
            )
        ],
        sources=[
            SourceCitation(source_id=sid, relevance="primary", used_for="auth")
            for sid in source_ids
        ],
        assumptions=[],
        confidence=confidence,
        reasoning="Derived from retrieved budgets.",
    )


def test_verify_citations_grounded_ok():
    chunks = [_chunk(1), _chunk(2)]
    estimate = _estimate(source_ids=[1, 2], task=_task(sources=[_ref(1)]))
    report = verify_citations(estimate, chunks)
    assert len(report.grounded_ok) == 1
    assert not report.dangling_citations
    assert not report.has_dangling


def test_verify_citations_flags_dangling():
    chunks = [_chunk(1), _chunk(2)]
    estimate = _estimate(
        source_ids=[1, 99],
        task=_task(sources=[_ref(42), _ref(1)]),
    )
    report = verify_citations(estimate, chunks)
    assert len(report.dangling_citations) == 2  # task line + top-level source 99
    task_dangling = next(d for d in report.dangling_citations if d.module_name == "Authentication")
    assert task_dangling.invalid_chunk_ids == ["42"]
    assert "99" in report.fabricated_chunk_ids


def test_verify_citations_insufficient_data():
    chunks = [_chunk(1)]
    estimate = _estimate(
        source_ids=[],
        task=_task(name="Novel feature", grounded=False, sources=[]),
    )
    report = verify_citations(estimate, chunks)
    assert len(report.insufficient_data) == 1
    assert not report.dangling_citations


def test_validate_citations_all_valid_returns_empty():
    chunks = [_chunk(1), _chunk(2)]
    estimate = _estimate(source_ids=[1, 2], task=_task(sources=[_ref(1)]))
    assert validate_citations(estimate, chunks) == []


def test_validate_citations_flags_fabricated_ids():
    chunks = [_chunk(1), _chunk(2)]
    estimate = _estimate(
        source_ids=[1, 99],
        task=_task(sources=[_ref(42), _ref(1)]),
    )
    assert validate_citations(estimate, chunks) == [42, 99]


def test_validate_citations_no_sources_is_valid():
    chunks = [_chunk(1)]
    estimate = _estimate(
        source_ids=[],
        task=_task(grounded=False, sources=[]),
    )
    assert validate_citations(estimate, chunks) == []


def test_validate_citations_empty_retrieval_flags_every_cited_id():
    estimate = _estimate(source_ids=[1], task=_task(sources=[_ref(2)]))
    assert validate_citations(estimate, []) == [1, 2]


def test_check_coherence_insufficient_with_nulls_is_coherent():
    estimate = Estimate(
        total_engineer_days=None,
        duration_weeks=None,
        confidence="insufficient",
        reasoning="no sources",
        insufficient_context_explanation="No relevant budgets retrieved.",
    )
    assert check_coherence(estimate) is True


def test_check_coherence_insufficient_with_numbers_is_incoherent():
    estimate = Estimate(
        total_engineer_days=10,
        duration_weeks=2,
        confidence="insufficient",
        reasoning="contradiction",
        insufficient_context_explanation="",
    )
    assert check_coherence(estimate) is False


def test_task_item_grounded_requires_sources():
    with pytest.raises(ValueError, match="grounded=True"):
        TaskItem(
            name="X",
            engineer_days=5,
            rationale="r",
            grounded=True,
            sources=[],
        )


def test_task_item_ungrounded_rejects_hours():
    with pytest.raises(ValueError, match="engineer_days"):
        TaskItem(
            name="X",
            engineer_days=5,
            rationale="r",
            grounded=False,
            sources=[],
        )


def test_check_coherence_non_insufficient_always_true():
    estimate = _estimate(source_ids=[1], confidence="low")
    assert check_coherence(estimate) is True
