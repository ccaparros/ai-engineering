# Documentación del Proyecto — AI Engineering Estimator

> **Repositorio:** `ai-engineering` — monorepo de dos proyectos para el Máster en AI Engineering.
> **Última actualización:** Sesión 10 (RRF + reranker cross-encoder).

---

## 1. Visión general del monorepo

El repositorio contiene dos proyectos que colaboran a través de HTTP:

| Proyecto | Stack | Rol | Puerto |
|---|---|---|---|
| `estimator/` | **FastAPI** (Python 3.11, uv) | Servicio IA: prompts, LLM, guardrails, cachés, RAG | `8000` |
| `estimator-web/` | **Rails 8** (Ruby, Hotwire, Tailwind, Postgres) | Frontend + backend de negocio. Cliente de referencia que consume el servicio IA | `3000` |

Ambos se orquestan con un `docker-compose.yml` raíz que levanta 5 servicios:

```
┌────────────────────────────────────────────────────┐
│                  Docker Compose                     │
│                                                    │
│  estimator:8000     ← FastAPI (hot reload)         │
│  redis:6379         ← Redis Stack (cachés + vectores) │
│  estimator-postgres:5433 ← pgvector (documentos + chunks) │
│  estimator-web:3000  ← Rails 8 + Hotwire           │
│  postgres:5432      ← PostgreSQL (datos de Rails)  │
└────────────────────────────────────────────────────┘
```

> ⚠️ **Importante:** Hay **dos** instancias de Postgres a propósito: `estimator-postgres` (pgvector, puerto 5433) para el servicio IA y `postgres` (alpine, puerto 5432) para Rails.

---

## 2. El servicio IA: `estimator` (FastAPI)

### 2.1. Filosofía de diseño

El estimador **apila tres arquitecturas de IA** de forma aditiva sobre una base común, y todas componen a través de un único **conductor** (`EstimationService`). Ninguna capa de generación conoce a sus hermanas.

```
        ┌──────────────────────────────────┐
        │      CONDUCTOR                   │
        │  (domain/estimation_service.py)  │
        └──────┬────────┬────────┬─────────┘
               │        │        │
          ┌────▼───┐┌───▼────┐┌──▼────────┐
          │  CAG   ││  RAG   ││  Agentic   │
          │ (cache)││(retrieve)││(Actor-Critic)│
          └────────┘└────────┘└────────────┘
               │        │        │
          ┌────▼────────▼────────▼─────────┐
          │         FOUNDATION             │
          │  (llm, prompts, guardrails)    │
          └────────────────────────────────┘
```

### 2.2. Las tres arquitecturas de IA

#### CAG — Cache-Augmented Generation (`generation/cag/`)

Responde **sin tocar el LLM** cuando ya existe una respuesta equivalente:

1. **Cache exacto** (`exact.py`): clave SHA-256 sobre `(descripción, project_type, detail_level, output_format, prompt_version, model)`. El más barato.
2. **Cache semántico** (`semantic.py`): búsqueda por similitud de coseno ≥ `SEMANTIC_CACHE_THRESHOLD` (0.85) usando Redis Stack (RediSearch + vectores). Mismo bucket: `prompt_version:project_type:detail_level:output_format`.

Ambos caches particionan por modelo (si cambias de modelo en runtime, no reutilizas cachés del modelo anterior).

#### RAG — Retrieval-Augmented Generation (`generation/rag/`)

Convierte un corpus de presupuestos históricos en conocimiento citable. El pipeline completo es:

```
Transcripción → reformulate_query → compose_search_text → embed →
  → retrieve (vector/híbrido + reranker opcional) →
    → truncate_to_token_budget → build_context_block (XML <source>) →
      → generate_estimate (LLM con Instructor) →
        → validate_citations (un reintento correctivo) →
          → check_coherence → Estimate final
```

**Subcomponentes del RAG:**

| Módulo | Responsabilidad |
|---|---|
| `chunking/` | Trocea presupuestos en chunks por componente (`JSONStructuralChunker`) |
| `embedding/` | `OpenAIEmbedder` — `text-embedding-3-small`, 1536 dimensiones |
| `store/` | Persistencia pgvector: tablas `documents` + `chunks`, índice HNSW |
| `retriever.py` | `SemanticRetriever` — k-NN por distancia coseno |
| `retrieval/pipeline.py` | **Punto único de entrada `retrieve()`** — orquesta búsqueda vectorial, híbrida (RRF) y reranking |
| `retrieval/fusion.py` | **Reciprocal Rank Fusion (RRF)** — fusiona rankings por posición, no por score |
| `retrieval/reranker.py` | Cross-encoder que reordena los candidatos recuperados |
| `context_assembler.py` | Trunca al token budget y ensambla el bloque `<source>` XML |
| `query_reformulator.py` | `reformulate_query()` + `compose_search_text()` — convierte transcripción en query estructurada |
| `estimator.py` | `estimate_from_transcript()` — orquestador completo del pipeline RAG |
| `validation.py` | `validate_citations()` + `check_coherence()` — validación post-generación |
| `idempotency.py` | Almacén de idempotencia (Redis o in-memory) |
| `ingest_service.py` | Orquestación chunk → embed → persist en una transacción |

#### Agentic (`generation/agentic/`)

Bucle **Actor-Crítico-Boss**: el Boss orquesta iteraciones donde el Actor genera y el Crítico audita, apoyado en la conversación multi-turno (`generation/conversation/`). Itera hasta que el Crítico acepta o se alcanza `boss_max_iterations` (default 2).

### 2.3. Estructura de capas y reglas de dependencias

```
app/
├── config.py              # Settings singleton (@lru_cache)
├── dependencies.py         # Composition root: wiring de singletons
├── main.py                 # Factory FastAPI + lifespan + middlewares
│
├── foundation/             # Plomería sin opinión de arquitectura AI
│   ├── llm/                #   LLMWrapper (LiteLLM + Instructor) + runtime_config
│   ├── prompts/            #   Jinja2 templates versionados (v1, v2, v3)
│   ├── guardrails/         #   Input (moderación, injection, PII) / Output (filter)
│   ├── attachments/        #   Extracción de texto de PDF/DOCX
│   └── persistence/        #   SQLAlchemy engine + repositorios
│
├── domain/                 # Contrato + conductor
│   ├── schemas/            #   EstimationRequest/Result/Response, ACBResponse, etc.
│   └── estimation_service.py  # ÚNICO punto de composición entre arquitecturas
│
├── generation/             # Las 3 arquitecturas + substrato conversacional
│   ├── cag/                #   exact.py (SHA-256) + semantic.py (Redis vectorial)
│   ├── rag/                #   Chunking, embedding, store, retrieval, estimator
│   ├── agentic/            #   boss.py + critic.py (Actor-Critic-Boss)
│   └── conversation/       #   Modelos, store, compresión, metadata
│
├── ingestion/              # Pipeline batch offline que alimenta RAG
│   └── catalog/, loaders/, parsers/, cleaning/, pii/, orchestrator.py
│
└── api/                    # Transporte: routers finos, sin lógica de negocio
    ├── estimations.py      #   POST /api/v1/estimate
    ├── sessions.py         #   /sessions/*
    ├── routers/estimate.py        #   POST /v1/estimate/from-transcript (S09)
    ├── routers/retrieval.py       #   POST /v1/retrieval/search (S09)
    ├── routers/estimate_stages.py #   Endpoints por etapa (wizard Rails)
    ├── embeddings.py       #   POST /embeddings/ingest + /embeddings/compare
    ├── search.py           #   POST /search (legacy S08)
    └── config.py           #   GET/PUT /api/v1/config/models
```

**Regla de oro:** Los hermanos de `generation/` (cag, rag, agentic) **nunca** se importan entre sí. Solo se encuentran en el conductor (`domain/estimation_service.py`). La única excepción: `agentic` puede importar `conversation`.

---

## 3. Flujos principales de petición

### 3.1. Flujo CAG — Estimación transaccional (`POST /api/v1/estimate`)

```
POST /api/v1/estimate
  └→ api/estimations.py                          (HTTP fino, mapeo de errores)
       └→ domain/estimation_service.py::estimate()
            1. foundation/guardrails/input.py      (moderación + injection + PII)
            2. generation/cag/exact.py             (acierto exacto SHA-256) → return si hit
            3. generation/cag/semantic.py          (similitud vectorial redisvl) → return si hit
            4. foundation/prompts/loader.py        (Jinja2 versionado)
            5. foundation/llm/wrapper.py           (Instructor + Pydantic validators + re-prompt)
            6. foundation/guardrails/output.py     (filter de scope)
            7. cag exacto + semántico              (escribir en ambos cachés)
            8. return EstimationResponse
```

**Orden intencionado:**
- Los guardrails van **antes** de cualquier caché (contenido malicioso o con PII nunca se sirve de caché).
- El caché exacto va **antes** del semántico (es más barato: no requiere embedding).
- La escritura en caché va **después** de la validación de salida (nunca cacheamos estimaciones fallidas).

### 3.2. Flujo RAG — De transcripción a estimación (`POST /v1/estimate/from-transcript`)

Este es el flujo que cierra el bucle que el proyecto perseguía desde el día uno:

```
POST /v1/estimate/from-transcript           ← auth: ESTIMATE_API_KEY, rate: 10/min
  └→ api/routers/estimate.py::from_transcript()
       └→ generation/rag/estimator.py::estimate_from_transcript()
            │
            ├─ 0. [IDEMPOTENCIA] lookup en Redis/Mem → return si cacheado
            │
            ├─ 1. [REFORMULACIÓN] reformulate_query(transcript)
            │      Transcripción cruda → EstimationQuery estructurado
            │      (project_name, sector, features, scale, etc.)
            │
            ├─ 2. [EMBEDDING] compose_search_text(query) → embed_one()
            │      Vector 1536-dim con text-embedding-3-small
            │
            ├─ 3. [RETRIEVAL] retrieve() — pipeline unificado de recuperación
            │      │
            │      ├─ search_mode="vector"  → k-NN denso (S09)
            │      ├─ search_mode="hybrid"  → vectorial + léxico fusionados con RRF (S10)
            │      │     ├─ Rama vectorial: cosine distance sobre pgvector (HNSW)
            │      │     └─ Rama léxica:   ts_rank_cd sobre tsvector (postgres FTS)
            │      │     └─ FUSIÓN RRF:    sum(1 / (k + rank)) por cada rama
            │      │
            │      └─ rerank=True → recall_k=50 → cross-encoder reordena → top rerank_top_n
            │
            ├─ 4. [SOFT-FAIL] Si no hay resultados sobre el umbral → Estimate(confidence="insufficient")
            │
            ├─ 5. [TRUNCATE + ASSEMBLE] truncate_to_token_budget() + build_context_block()
            │      Bloque XML con <source id="N"> delimitando chunks
            │
            ├─ 6. [GENERATION] generate_estimate() → LLM con Instructor
            │      Modelo: GENERATION_MODEL (default gpt-5), reasoning_effort="high"
            │      Emite Estimate con modules→tasks, total_engineer_days, sources
            │
            ├─ 7. [VALIDACIÓN DE CITAS] validate_citations()
            │      Si detecta ids inventados → un reintento correctivo → si falla: confidence="low"
            │
            ├─ 8. [COHERENCIA] check_coherence()
            │      Regla: si confidence="insufficient" → sin números ni módulos
            │      Un reintento → si falla: MalformedEstimateError
            │
            └─ 9. [IDEMPOTENCIA] store.set() → cachear resultado
```

### 3.3. Reciprocal Rank Fusion (RRF) — `retrieval/fusion.py`

El archivo que tienes abierto implementa la fusión de rankings. Es **el pegamento entre la búsqueda vectorial y la léxica** en modo híbrido:

```python
def reciprocal_rank_fusion(rankings: list[list[int]], *, k: int = 60):
    """
    score(chunk_id) = sum( 1 / (k + position) )  para cada ranking donde aparece
    
    - k=60 (Cormack et al.): aplanado, exige que un documento esté bien en AMBAS ramas
    - k pequeño: un #1 en una sola rama puede dominar
    """
```

¿Por qué RRF y no normalizar scores? Porque la rama vectorial produce **distancia coseno** (menor = mejor) y la léxica produce **`ts_rank_cd`** (mayor = mejor). Normalizarlas a una escala común es frágil y depende del corpus. RRF solo confía en el **orden** (posición) que cada rama asigna.

### 3.4. Flujo Agentic — Actor-Critic-Boss (`POST /sessions/:id/estimate-acb`)

```
POST /sessions/:id/estimate-acb
  └→ api/sessions.py → domain/estimation_service.py::estimate_with_acb()
       └→ Boss.orchestrate()
            ├─ Itera hasta boss_max_iterations (default 2)
            ├─ Por cada iteración:
            │    1. Actor genera estimación (sobre la conversación)
            │    2. Critic audita y emite CriticFeedback (score + issues)
            │    3. Si score ≥ UMBRAL → aceptar y salir
            │    4. Si no → el Boss decide continuar o parar
            └─ Return ACBResponse con traza completa
```

---

## 4. Infraestructura de datos

```
┌──────────────────────────────────────────────────┐
│  estimator-postgres:5433  (pgvector)             │
│                                                  │
│  ┌─ documents                                    │
│  │   id, source_path, raw_text, metadata JSONB   │
│  │                                               │
│  ┌─ chunks                                       │
│  │   id, document_id (FK), content,              │
│  │   chunk_type, embedding vector(1536),         │
│  │   metadata JSONB, tsvector                     │
│  │   └─ índice HNSW sobre embedding              │
│  └─ índice GIN sobre tsvector (búsqueda léxica)  │
│                                                  │
│  redis:6379  (Redis Stack)                       │
│  ┌─ Caché exacto (string, SHA-256 → JSON)        │
│  ┌─ Caché semántico (RediSearch + vectores)      │
│  ┌─ Idempotency store (transcripciones cacheadas)│
│  └─ Runtime config (overrides de modelo)          │
└──────────────────────────────────────────────────┘
```

---

## 5. El cliente: `estimator-web` (Rails 8)

El frontend sigue la misma organización por contextos que el servicio IA:

| Contexto Rails | Sesión | Endpoint FastAPI | UI |
|---|---|---|---|
| `estimation` | S04 | `POST /api/v1/estimate` | `/estimations` |
| `conversation` | S05 | `/sessions/*` | `/chat_sessions` |
| `rag` | S07–S10 | `/embeddings/compare`, `/v1/retrieval/search`, `/v1/estimate/from-transcript` | `/rag/chunking_comparisons` |
| `ai` (Ajustes) | Transversal | `GET/PUT /api/v1/config/models` | `/ai_settings` |

**Reglas del cliente:**
1. **Solo `app/services/estimator_ai/` habla HTTP** con FastAPI. Ningún controller usa Faraday directamente.
2. **Los POROs espejan los schemas Pydantic 1:1** (`from_hash` ↔ `model_validate`).
3. **Los contextos no se importan entre sí** (misma regla de siblings que el servicio).
4. **El cliente nunca habla con OpenAI/Anthropic directamente.** Solo con el servicio IA.

---

## 6. Pipeline de ingesta (offline)

El corpus de presupuestos históricos se ingiere a través de un pipeline batch:

```
data/budgets_sample.json                (17 presupuestos)
  └→ ingestion/catalog/                 (catálogo versionado)
       └→ loaders/                      (carga desde JSON)
            └→ parsers/                 (parseo de texto)
                 └→ cleaning/           (limpieza + normalización)
                      └→ pii/           (pseudonimización PII)
                           └→ documents → POST /embeddings/ingest
                                └→ chunking/JSONStructuralChunker
                                     └→ embedding/OpenAIEmbedder
                                          └→ store/pgvector
```

La ingesta online se hace vía `POST /embeddings/ingest`, que es idempotente (409 si ya existe).

---

## 7. Resumen de endpoints

| Endpoint | Auth | Rate | Descripción |
|---|---|---|---|
| `POST /api/v1/estimate` | No | Ilimitado | Estimación transaccional (CAG) |
| `POST /v1/estimate/from-transcript` | `ESTIMATE_API_KEY` | 10/min | Transcripción → estimación (RAG) |
| `POST /v1/retrieval/search` | `RETRIEVAL_API_KEY` | 120/min | Búsqueda semántica con filtros |
| `POST /sessions/:id/estimate-acb` | No | — | Estimación Agentic (Actor-Critic-Boss) |
| `POST /embeddings/ingest` | No | — | Ingesta de presupuestos en pgvector |
| `POST /embeddings/compare` | No | — | Comparación de estrategias de chunking |
| `POST /search` | No | — | Búsqueda legacy (S08) |
| `GET/PUT /api/v1/config/models` | No | — | Overrides de modelo en runtime |

---

## 8. Evolución por sesiones

| Sesión | Qué se construyó | Dónde vive |
|---|---|---|
| S01–S03 | Foundation: LLMWrapper, prompts versionados, configuración | `foundation/` |
| S04 | CAG: caché exacto + semántico, guardrails, schema contract | `generation/cag/`, `domain/schemas/` |
| S05 | Conversación multi-turno + ACB, compresión, tiers | `generation/conversation/`, `generation/agentic/` |
| S06 | Pipeline de ingesta offline: catálogo, parsers, limpieza, PII | `ingestion/` |
| S07 | Chunking + embeddings + comparación de estrategias | `generation/rag/chunking/`, `embedding/` |
| S08 | Persistencia pgvector, SemanticRetriever, índice HNSW | `generation/rag/store/`, `retriever.py` |
| S09 | **Cierre del bucle**: transcript → estimación, RAG pipeline completo | `generation/rag/estimator.py`, `api/routers/` |
| S10 | Búsqueda híbrida (RRF) + reranker cross-encoder | `generation/rag/retrieval/` |

---

## 9. Configuración clave (`.env`)

```bash
# LLM
OPENAI_API_KEY=sk-...
PRIMARY_MODEL=gpt-4o
FALLBACK_MODEL=gpt-4o-mini

# Embeddings
EMBEDDING_MODEL=text-embedding-3-small

# Caché semántico
SEMANTIC_CACHE_THRESHOLD=0.85
SEMANTIC_CACHE_TTL=86400

# RAG (S09+)
RETRIEVAL_API_KEY=...
ESTIMATE_API_KEY=...
RETRIEVAL_TOP_K=10
RETRIEVAL_DISTANCE_THRESHOLD=0.6
GENERATION_MODEL=gpt-5
GENERATION_REASONING_EFFORT=high
MAX_CONTEXT_TOKENS=16384
RRF_K=60

# Infra
REDIS_URL=redis://redis:6379
DATABASE_URL=postgresql+asyncpg://...
```

---

## 10. Cómo ejecutar el proyecto

```bash
# Desde la raíz del monorepo — levanta todo
docker compose up --build

# Solo el servicio IA + sus dependencias
docker compose up estimator estimator-postgres redis

# Tests del servicio IA
cd estimator && uv run pytest -v

# Tests del cliente Rails
cd estimator-web && docker compose exec estimator-web bin/rails test
```

- **Swagger:** `http://localhost:8000/docs`
- **ReDoc:** `http://localhost:8000/redoc`
- **Health:** `GET http://localhost:8000/health`
- **Rails:** `http://localhost:3000`
