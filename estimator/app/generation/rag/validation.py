"""Post-generation checks for grounded estimates (Session 9 + 11).

Three independent guards run after the LLM returns an :class:`Estimate`:

* :func:`verify_citations` — line-level check that every cited ``chunk_id`` was
  actually retrieved; distinguishes grounded lines, dangling citations and
  explicitly ungrounded lines.
* :func:`validate_citations` — legacy helper returning fabricated ids (int) for
  the corrective retry loop; delegates to :func:`verify_citations`.
* :func:`check_coherence` — the ``insufficient`` confidence level has a strict
  shape (no numbers, an explanation present); a violation is a malformed
  response, not a valid estimate.
"""

from __future__ import annotations

import structlog

from app.generation.rag.schemas import (
    CitationReport,
    Estimate,
    LineCitationStatus,
    RetrievedChunk,
)

log = structlog.get_logger()


def verify_citations(
    estimate: Estimate,
    retrieved_chunks: list[RetrievedChunk],
) -> CitationReport:
    """Flag any line whose cited chunk_id was never in the retrieved context.

    Walks every task under ``estimate.modules`` and classifies each line as:

    * ``grounded_ok`` — ``grounded=True`` and every ``chunk_id`` is in the
      retrieved set.
    * ``dangling_citation`` — ``grounded=True`` but at least one ``chunk_id`` is
      absent from the retrieved context (hallucinated attribution).
    * ``insufficient_data`` — ``grounded=False`` (explicitly ungrounded line).
    * ``integrity_violation`` — schema-level grounding rule broken at runtime
      (e.g. ``grounded=True`` with empty sources).

    Top-level ``estimate.sources`` citations are also checked; fabricated ids
    surface as dangling entries on a synthetic line keyed ``(estimate, source)``.

    Parameters
    ----------
    estimate:
        The generated estimate to inspect.
    retrieved_chunks:
        The chunks the estimate was supposed to be grounded in.

    Returns
    -------
    CitationReport
        Structured report with per-line status buckets.
    """
    valid_ids = {str(chunk.id) for chunk in retrieved_chunks}

    report = CitationReport()

    for module in estimate.modules:
        for task in module.tasks:
            cited = [ref.chunk_id for ref in task.sources]
            invalid = sorted({cid for cid in cited if cid not in valid_ids})
            base = {"module_name": module.name, "task_name": task.name, "cited_chunk_ids": cited}

            if task.grounded:
                if not task.sources:
                    report.integrity_violations.append(
                        LineCitationStatus(
                            **base,
                            status="integrity_violation",
                            invalid_chunk_ids=[],
                        )
                    )
                elif invalid:
                    report.dangling_citations.append(
                        LineCitationStatus(
                            **base,
                            status="dangling_citation",
                            invalid_chunk_ids=invalid,
                        )
                    )
                else:
                    report.grounded_ok.append(
                        LineCitationStatus(**base, status="grounded_ok", invalid_chunk_ids=[])
                    )
            else:
                report.insufficient_data.append(
                    LineCitationStatus(**base, status="insufficient_data", invalid_chunk_ids=[])
                )

    # Top-level aggregate citations (legacy field).
    for citation in estimate.sources:
        cid = str(citation.source_id)
        if cid not in valid_ids:
            report.dangling_citations.append(
                LineCitationStatus(
                    module_name="(estimate)",
                    task_name=citation.used_for,
                    status="dangling_citation",
                    cited_chunk_ids=[cid],
                    invalid_chunk_ids=[cid],
                )
            )

    return report


def validate_citations(
    estimate: Estimate,
    retrieved_chunks: list[RetrievedChunk],
) -> list[int]:
    """Return the cited source ids that were never retrieved (fabricated).

    Thin wrapper over :func:`verify_citations` for the orchestrator's corrective
    retry loop. Returns sorted, de-duplicated **integer** ids parsed from
    dangling line-level ``chunk_id`` strings and top-level ``source_id`` values.

    An empty list means every citation is valid (including estimates that cite
    nothing at all).
    """
    report = verify_citations(estimate, retrieved_chunks)
    fabricated: set[int] = set()
    for cid in report.fabricated_chunk_ids:
        try:
            fabricated.add(int(cid))
        except ValueError:
            pass
    return sorted(fabricated)


def log_citation_report(report: CitationReport, *, request_id: str) -> None:
    """Emit a structured citation verification summary correlated by request_id."""
    log.info(
        "citation_verification",
        request_id=request_id,
        grounded_ok=len(report.grounded_ok),
        dangling_citations=len(report.dangling_citations),
        insufficient_data=len(report.insufficient_data),
        integrity_violations=len(report.integrity_violations),
        fabricated_chunk_ids=report.fabricated_chunk_ids,
        has_dangling=report.has_dangling,
    )
    if report.dangling_citations:
        for line in report.dangling_citations:
            log.warning(
                "dangling_citation",
                request_id=request_id,
                module=line.module_name,
                task=line.task_name,
                invalid_chunk_ids=line.invalid_chunk_ids,
            )


def check_coherence(estimate: Estimate) -> bool:
    """Return whether the estimate's confidence level matches its content.

    When ``confidence == "insufficient"``: both numeric totals must be ``None``,
    ``modules`` must be empty, and ``insufficient_context_explanation`` must be
    non-empty. Any other confidence level is always considered coherent here
    (the numeric checks belong to the schema/business rules, not to this guard).
    """
    if estimate.confidence != "insufficient":
        return True
    return (
        estimate.total_engineer_days is None
        and estimate.duration_weeks is None
        and not estimate.modules
        and bool(estimate.insufficient_context_explanation)
    )
