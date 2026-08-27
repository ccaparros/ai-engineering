# Evaluación y monitorización

Sesión 16 — golden set de producción.

El smoke test dice que el sistema **responde**. Esta capa dice si responde
**bien**, cuánto tarda y cuánto cuesta. Evaluar y testear son cosas distintas:
en CI se mockea el modelo porque CI testea el código; el harness de aquí llama
al modelo real, de forma deliberada, contra el servicio desplegado.

El `/health` no entra en este documento. Un probe no llama al modelo.

---

## Cómo se lanza la evaluación

Desde `ai-service/`, con el servicio IA alcanzable (compose de desarrollo
publica el 8000; en el compose estricto hay que llamar desde dentro de la red
o a través del backend de negocio):

```bash
cd ai-service

# El set completo (incluye un caso RAG que gasta más tokens)
uv run python eval/run_eval.py --base-url http://localhost:8000

# Más barato: solo el camino CAG (`POST /api/v1/estimate`)
uv run python eval/run_eval.py --skip-endpoint from-transcript
```

Credenciales por entorno, nunca en el repo:

| Variable | Header | Cuándo |
|---|---|---|
| `AI_SERVICE_URL` | — | URL del servicio. Por defecto `http://localhost:8000` |
| `AI_SERVICE_TOKEN` | `X-Service-Token` | Si el middleware está activo (cualquier despliegue real) |
| `ESTIMATE_API_KEY` | `X-API-Key` | Solo para casos `from-transcript` / `task-hours` |

Cada ejecución escribe `eval/reports/<timestamp>.json` y copia el mismo
contenido a `eval/reports/latest.json`. Esa serie es la que permite, en el
directo, ver si un cambio de prompt ha degradado la calidad.

Para pintar el informe:

```bash
uv run python eval/render_dashboard.py
# abre eval/reports/dashboard.html
```

Una captura del panel está en `eval/reports/dashboard.png`.

### Qué mide el informe

| Métrica | Significado |
|---|---|
| `within_range_rate` | Fracción de estimaciones que caen en el rango aceptable. Es la "tasa de acierto". Una estimación no es una cifra exacta, es un intervalo razonable. |
| `mean_absolute_error` | Error medio frente al valor de referencia. Dice **cuánto** falla, no solo si falla. |
| `abstention_correct` | Si el sistema se abstuvo en los casos sin datos. Es una señal de seguridad. |
| `mean_latency_ms` | Latencia media por petición del harness. |

El golden set vive en `eval/golden_set.json`. Cinco transcripciones CAG
(fácil, medio, pipeline, borde HIPAA, abstención) más un caso RAG anclado a
`BUD-2024-001` (~60 engineer-days). Los rangos no están puestos a ojo: salen
de `evals/golden_dataset.json` y de `evals/golden_generation_s11.json`.

El caso `case-005` no tiene precedente útil. La respuesta correcta no es un
número, es que el sistema reconozca que no sabe (`Out of scope:` /
`confidence_pct < 30` en CAG; `confidence=insufficient` en RAG).

---

## Cómo se lee el dashboard

Hay dos paneles, complementarios.

### 1. Constantes vitales (producción, todo el rato)

Instrumentación: cada petición de estimación registra latencia, tokens, coste
estimado y status (`app/foundation/observability.py`). El middleware
(`app/api/metrics.py`) lo hace **después** de asignar el `X-Request-ID` y
**nunca** sobre `/health`.

- JSON: `GET /api/v1/metrics/summary`
- Panel: `GET /api/v1/metrics/dashboard`

Las tres señales mínimas:

1. **Latencia** por petición (media y p95).
2. **Coste** por petición (derivado del recuento de tokens × tarifa del modelo).
3. **Tasa de error** (proporción de respuestas que no son 2xx).

El anillo es **in-process**: se vacía al reiniciar el contenedor y no se
comparte entre réplicas. Sirve para ver el pulso de *esta* instancia.

Desde el host, con el override de desarrollo:

```bash
curl -H "X-Service-Token: $AI_SERVICE_TOKEN" \
  http://localhost:8000/api/v1/metrics/dashboard
```

### 2. Logfire (histórico duradero)

Si `LOGFIRE_TOKEN` está en el entorno, el mismo evento `estimate_request` se
exporta a [Pydantic Logfire](https://logfire.pydantic.dev) junto a los spans
HTTP que ya instrumentó la Sesión 13. Consulta de partida:

```
estimate_request
```

Columnas útiles: `latency_ms`, `estimated_cost`, `status`, `prompt_tokens`,
`completion_tokens`, `path`. Un dashboard de Logfire con esas tres señales
(latencia p95, coste medio, tasa de no-2xx) es el panel de producción cuando
el anillo in-process se queda corto.

Sin token, los spans se generan en local y no se exporta nada. El arranque
nunca depende de Logfire.

---

## Qué no hace este sistema

- **No corre en cada commit.** Gasta tokens y no es determinista. Los jobs
  `evaluate-golden-set` / `regression-gate` / `ab-test` en
  `.github/workflows/ci.yml` siguen comentados a propósito (`TODO(S16)`);
  la cadencia correcta es nocturna o bajo demanda.
- **No sustituye a pytest.** Los tests de `tests/test_eval_harness.py` y
  `tests/api/test_metrics.py` comprueban la lógica de comparación y que el
  healthcheck no se cuela en el anillo. No llaman al modelo.
- **No usa el healthcheck como test de calidad.** `/health` es liveness;
  `/health/ready` mira Postgres y Redis. Que el modelo estime con acierto es
  trabajo de este golden set y de este dashboard.
