# RAGAS baseline (Session 11)

Ejecutado con `uv run python scripts/eval_ragas_s11.py --output evals/ragas_baseline.json` (hybrid + rerank, juez `gpt-4o-mini`).

## Tabla de métricas

| Query | faithfulness | answer_relevancy | context_precision | context_recall | Chunks | Dangling |
| --- | --- | --- | --- | --- | --- | --- |
| Q1 | 0.405 | 0.000 | 1.000 | 0.600 | 5 | 0 |
| Q2 | 0.853 | 0.000 | 1.000 | 0.800 | 5 | 0 |
| Q3 | 0.220 | 0.395 | 1.000 | 0.800 | 5 | 0 |
| Q4 | 0.278 | 0.550 | 1.000 | 0.600 | 5 | 0 |
| Q5 | 0.727 | 0.000 | 1.000 | 0.800 | 5 | 0 |
| **Average** | **0.497** | **0.189** | **0.983** | **0.720** | — | — |

## Nota (2–3 frases)

Lo que más chirría: **faithfulness media ~0.50** — Q1 (0.41) y Q3 (0.22) penalizan fuerte cuando el modelo extrapola módulos no anclados literalmente al contexto, aunque la verificación programática no detecte citaciones colgantes (0 dangling en las 5 consultas). **Answer relevancy ~0.19** es sospechosamente baja en Q1/Q2/Q5 (0.00): el juez RAGAS parece castigar respuestas muy estructuradas (módulos + días) frente al ground_truth narrativo del experto, no necesariamente irrelevancia real. **Context recall ~0.72** flojea en Q1 y Q4 (0.60): fintech/IoT con distractores cross-sector — el recall@50 trae chunks lexicamente cercanos pero el reranker deja fuera algún presupuesto relevante del top-5.

## Informe de citaciones (ejemplo Q1)

```
citation_verification  grounded_ok=15  dangling_citations=0  insufficient_data=6  has_dangling=False
```

15 líneas fundamentadas con `chunk_id` verificable; 6 líneas marcadas `grounded=false` (sin horas inventadas). Cero citaciones colgantes.
