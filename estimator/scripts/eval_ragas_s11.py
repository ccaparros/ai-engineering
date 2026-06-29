#!/usr/bin/env python3
"""Run RAGAS generation evaluation over the Session 11 golden set.

For each query in ``evals/golden_generation.json`` the script:

1. Embeds the canonical query text and runs the Session 10 retrieval pipeline
   (hybrid + rerank by default, matching production settings).
2. Assembles the ``<source>`` context block passed to the generator.
3. Generates a grounded :class:`Estimate` via ``LLMWrapper``.
4. Verifies line-level citations with :func:`verify_citations`.
5. Feeds RAGAS the four inputs it needs per query and computes:

   * faithfulness
   * answer_relevancy
   * context_precision
   * context_recall

Usage (host, stack up + corpus ingested + OPENAI_API_KEY in .env)::

    uv sync --group dev
    uv run python scripts/eval_ragas_s11.py
    uv run python scripts/eval_ragas_s11.py --output evals/ragas_baseline.json

The script prints a markdown table (5 queries + average) and optionally
persists the full report as JSON.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.s08_common import require_embedder  # noqa: E402

from app.config import get_settings  # noqa: E402
from app.dependencies import get_token_encoder  # noqa: E402
from app.generation.rag.context_assembler import build_context_block, truncate_to_token_budget  # noqa: E402
from app.generation.rag.estimator import generate_estimate  # noqa: E402
from app.generation.rag.retrieval.pipeline import retrieve  # noqa: E402
from app.generation.rag.schemas import EstimationQuery, Estimate  # noqa: E402
from app.generation.rag.validation import log_citation_report, verify_citations  # noqa: E402

GOLDEN_PATH = ROOT / "evals" / "golden_generation.json"

METRICS = ("faithfulness", "answer_relevancy", "context_precision", "context_recall")


def estimate_to_text(estimate: Estimate) -> str:
    """Render an estimate as plain text for RAGAS (Spanish-friendly prose)."""
    if estimate.confidence == "insufficient":
        return (
            f"Confianza: insufficient. "
            f"{estimate.insufficient_context_explanation or estimate.reasoning}"
        )

    parts = [
        f"Confianza: {estimate.confidence}",
        f"Total días de ingeniero: {estimate.total_engineer_days}",
        f"Duración semanas: {estimate.duration_weeks}",
        f"Razonamiento: {estimate.reasoning}",
    ]
    for module in estimate.modules:
        parts.append(f"Módulo {module.name}:")
        for task in module.tasks:
            if task.grounded:
                src_bits = "; ".join(
                    f"chunk {s.chunk_id} ({s.document_id}): «{s.evidence[:120]}»"
                    for s in task.sources
                )
                parts.append(
                    f"  - {task.name}: {task.engineer_days} días. {task.rationale} "
                    f"Fuentes: {src_bits}"
                )
            else:
                parts.append(
                    f"  - {task.name}: sin datos suficientes (0 días). {task.rationale}"
                )
    if estimate.assumptions:
        parts.append("Supuestos:")
        for assumption in estimate.assumptions:
            parts.append(f"  - {assumption.description} ({assumption.impact})")
    return "\n".join(parts)


async def _run_query(
    entry: dict[str, Any],
    *,
    settings,
    embedder,
    encoder,
    search_mode: str,
    rerank: bool,
    chunk_types: list[str] | None,
) -> dict[str, Any]:
    """Run retrieval → assemble → generate for one golden query."""
    query_text = entry["query"]
    embedding = embedder.embed_one(query_text)

    retrieval = await retrieve(
        query_embedding=embedding,
        query_text=query_text,
        search_mode=search_mode,
        rerank=rerank,
        top_k=settings.RETRIEVAL_TOP_K,
        recall_k=settings.RETRIEVAL_RECALL_TOP_K,
        rerank_top_n=settings.RERANK_TOP_N,
        distance_threshold=settings.RETRIEVAL_DISTANCE_THRESHOLD,
        rrf_k=settings.RRF_K,
        chunk_types=chunk_types,
    )

    kept = truncate_to_token_budget(retrieval.chunks, settings.MAX_CONTEXT_TOKENS, encoder)
    context_block = build_context_block(kept)
    contexts = [chunk.content for chunk in kept]

    structured = EstimationQuery(function=entry["transcript"][:500])
    if retrieval.low_confidence or not kept:
        answer = (
            "Confianza: insufficient. "
            "No se recuperaron presupuestos históricos suficientemente relevantes."
        )
        citation_report = None
        estimate = None
    else:
        estimate = await generate_estimate(context_block, structured_query=structured)
        citation_report = verify_citations(estimate, kept)
        log_citation_report(citation_report, request_id=f"ragas-{entry['id']}")
        answer = estimate_to_text(estimate)

    return {
        "id": entry["id"],
        "question": entry["transcript"],
        "answer": answer,
        "contexts": contexts,
        "ground_truth": entry["ground_truth"],
        "citation_report": citation_report.model_dump() if citation_report else None,
        "estimate": estimate.model_dump() if estimate else None,
        "chunks_retrieved": len(kept),
    }


def _run_ragas(rows: list[dict[str, Any]], *, judge_model: str) -> list[dict[str, float]]:
    """Compute the four RAGAS metrics for each row."""
    from langchain_openai import ChatOpenAI, OpenAIEmbeddings
    from ragas import EvaluationDataset, evaluate
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import (
        AnswerRelevancy,
        ContextPrecision,
        ContextRecall,
        Faithfulness,
    )

    dataset = EvaluationDataset.from_list(
        [
            {
                "user_input": row["question"],
                "response": row["answer"],
                "retrieved_contexts": row["contexts"],
                "reference": row["ground_truth"],
            }
            for row in rows
        ]
    )

    llm = LangchainLLMWrapper(ChatOpenAI(model=judge_model, temperature=0))
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

    result = evaluate(
        dataset,
        metrics=[
            Faithfulness(llm=llm),
            AnswerRelevancy(llm=llm, embeddings=embeddings),
            ContextPrecision(llm=llm),
            ContextRecall(llm=llm),
        ],
        llm=llm,
        embeddings=embeddings,
    )

    df = result.to_pandas()
    scores: list[dict[str, float]] = []
    for _, series in df.iterrows():
        scores.append({name: float(series[name]) for name in METRICS if name in series})
    return scores


def _print_table(rows: list[dict], metric_rows: list[dict[str, float]]) -> None:
    print("\n## RAGAS baseline — generation quality\n")
    header = "| Query | " + " | ".join(METRICS) + " | Chunks | Dangling |"
    print(header)
    print("| --- | " + " | ".join("---" for _ in METRICS) + " | --- | --- |")
    for row, scores in zip(rows, metric_rows, strict=True):
        dangling = 0
        if row.get("citation_report"):
            dangling = len(row["citation_report"].get("dangling_citations", []))
        cells = [row["id"]] + [f"{scores.get(m, 0.0):.3f}" for m in METRICS]
        cells += [str(row["chunks_retrieved"]), str(dangling)]
        print("| " + " | ".join(cells) + " |")

    averages = {m: statistics.fmean(s.get(m, 0.0) for s in metric_rows) for m in METRICS}
    avg_cells = ["**Average**"] + [f"**{averages[m]:.3f}**" for m in METRICS] + ["—", "—"]
    print("| " + " | ".join(avg_cells) + " |")


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Persist full report JSON (scores + per-query payloads).",
    )
    parser.add_argument(
        "--judge-model",
        default="gpt-4o-mini",
        help="OpenAI chat model used as RAGAS judge (default: gpt-4o-mini).",
    )
    parser.add_argument(
        "--search-mode",
        choices=("vector", "hybrid"),
        default="hybrid",
    )
    parser.add_argument("--rerank", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=ROOT / "evals" / "ragas_checkpoint.json",
        help="Save/load generation rows here to skip re-running the LLM pipeline.",
    )
    parser.add_argument(
        "--ragas-only",
        action="store_true",
        help="Skip generation; compute RAGAS from --checkpoint.",
    )
    args = parser.parse_args()

    settings = get_settings()
    golden = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    queries = golden["queries"]
    chunk_types = golden.get("chunk_types")

    if args.ragas_only:
        if not args.checkpoint.exists():
            print(f"ERROR: checkpoint not found at {args.checkpoint}", file=sys.stderr)
            return 1
        rows = json.loads(args.checkpoint.read_text(encoding="utf-8"))
        print(f"Loaded {len(rows)} rows from {args.checkpoint}")
    else:
        embedder = require_embedder()
        encoder = get_token_encoder()

        print(f"Running generation pipeline for {len(queries)} golden queries...")
        rows: list[dict[str, Any]] = []
        for entry in queries:
            print(f"  {entry['id']}...", flush=True)
            row = await _run_query(
                entry,
                settings=settings,
                embedder=embedder,
                encoder=encoder,
                search_mode=args.search_mode,
                rerank=args.rerank,
                chunk_types=chunk_types,
            )
            rows.append(row)

        args.checkpoint.write_text(
            json.dumps(rows, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        print(f"Generation checkpoint written to {args.checkpoint}")

    print("Computing RAGAS metrics (LLM-as-judge)...")
    metric_rows = _run_ragas(rows, judge_model=args.judge_model)
    _print_table(rows, metric_rows)

    if args.output:
        averages = {m: statistics.fmean(s.get(m, 0.0) for s in metric_rows) for m in METRICS}
        payload = {
            "metrics": METRICS,
            "averages": averages,
            "judge_model": args.judge_model,
            "search_mode": args.search_mode,
            "rerank": args.rerank,
            "rows": [
                {**row, "ragas": scores}
                for row, scores in zip(rows, metric_rows, strict=True)
            ],
        }
        args.output.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nReport written to {args.output}")

    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
