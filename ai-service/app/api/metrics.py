"""Production metrics surface (Session 16).

Thin transport around ``app.foundation.observability``:

* HTTP middleware records latency / tokens / cost / status on every estimate
  request and echoes them as response headers so the eval harness can read them
  without parsing logs.
* ``GET /api/v1/metrics/summary`` returns the in-process aggregates.
* ``GET /api/v1/metrics/dashboard`` is the self-contained panel — three signals,
  no external SaaS required. Logfire is the durable alternative when a token
  is configured.

Neither path calls the LLM. The healthcheck stays a healthcheck.
"""

from __future__ import annotations

import html
import time
from collections.abc import Awaitable, Callable

from fastapi import APIRouter, Request, Response
from fastapi.responses import HTMLResponse

from app.foundation.observability import (
    get_request_usage,
    recent_metrics,
    record_request_metrics,
    reset_request_usage,
    summarise_metrics,
)

router = APIRouter(prefix="/api/v1/metrics", tags=["metrics"])

# Paths whose latency is not an "estimate request". Probes and docs would
# dilute p95 and must never look like model traffic.
_SKIP_PREFIXES = (
    "/health",
    "/docs",
    "/redoc",
    "/openapi.json",
    "/api/v1/metrics",
)

_ESTIMATE_PREFIXES = (
    "/api/v1/estimate",
    "/v1/estimate",
)


def _is_estimate_path(path: str) -> bool:
    if path.startswith(_SKIP_PREFIXES):
        return False
    if any(path.startswith(prefix) for prefix in _ESTIMATE_PREFIXES):
        return True
    # Conversational CAG: /sessions/{id}/estimate and /estimate-acb
    return path.startswith("/sessions/") and "/estimate" in path


async def metrics_middleware(
    request: Request, call_next: Callable[[Request], Awaitable[Response]]
) -> Response:
    """Outermost-but-request-id-aware recorder. Registered after the
    correlation-id middleware so ``request.state.request_id`` is populated
    by the time we write the event (Starlette runs middleware in reverse
    registration order)."""
    if not _is_estimate_path(request.url.path):
        return await call_next(request)

    reset_request_usage()
    started = time.perf_counter()
    status_code = 500
    try:
        response = await call_next(request)
        status_code = response.status_code
    except Exception:
        latency_ms = (time.perf_counter() - started) * 1000
        usage = get_request_usage()
        request_id = getattr(request.state, "request_id", "") or "unknown"
        record_request_metrics(
            request_id=request_id,
            latency_ms=latency_ms,
            prompt_tokens=usage["prompt_tokens"],
            completion_tokens=usage["completion_tokens"],
            status="500",
            path=request.url.path,
            estimated_cost=usage["estimated_cost_usd"],
            model=usage.get("model"),
        )
        raise
    else:
        latency_ms = (time.perf_counter() - started) * 1000
        usage = get_request_usage()
        request_id = getattr(request.state, "request_id", "") or "unknown"
        event = record_request_metrics(
            request_id=request_id,
            latency_ms=latency_ms,
            prompt_tokens=usage["prompt_tokens"],
            completion_tokens=usage["completion_tokens"],
            status=str(status_code),
            path=request.url.path,
            estimated_cost=usage["estimated_cost_usd"],
            model=usage.get("model"),
        )
        response.headers["X-Latency-Ms"] = str(event["latency_ms"])
        response.headers["X-Prompt-Tokens"] = str(event["prompt_tokens"])
        response.headers["X-Completion-Tokens"] = str(event["completion_tokens"])
        response.headers["X-Estimated-Cost-Usd"] = str(event["estimated_cost"])
        return response


@router.get("/summary")
def metrics_summary() -> dict:
    """JSON snapshot of the three production signals. In-process only."""
    events = recent_metrics()
    return {"summary": summarise_metrics(events), "recent": events[-50:]}


@router.get("/dashboard", response_class=HTMLResponse)
def metrics_dashboard() -> HTMLResponse:
    """Minimal self-contained panel: latency, cost, error rate."""
    events = recent_metrics()
    summary = summarise_metrics(events)
    return HTMLResponse(_render_dashboard_html(summary, events))


def _fmt(value: object, suffix: str = "") -> str:
    if value is None:
        return "—"
    return f"{value}{suffix}"


def _render_dashboard_html(summary: dict, events: list[dict]) -> str:
    rows = []
    for event in reversed(events[-40:]):
        status = html.escape(str(event.get("status", "")))
        ok = status.startswith("2")
        klass = "ok" if ok else "err"
        path = html.escape(str(event.get("path") or ""))
        rid = html.escape(str(event.get("request_id") or "")[:8])
        rows.append(
            "<tr>"
            f"<td class='{klass}'>{status}</td>"
            f"<td>{event.get('latency_ms', '—')}</td>"
            f"<td>{event.get('estimated_cost', 0):.6f}</td>"
            f"<td>{event.get('prompt_tokens', 0)}/{event.get('completion_tokens', 0)}</td>"
            f"<td>{path}</td>"
            f"<td><code>{rid}</code></td>"
            "</tr>"
        )
    table_body = "\n".join(rows) or (
        "<tr><td colspan='6' class='empty'>Aún no hay peticiones de estimación "
        "en este proceso. Lanza el golden set o una estimación y recarga.</td></tr>"
    )
    error_pct = "—" if summary["error_rate"] is None else f"{summary['error_rate'] * 100:.1f}%"
    mean_cost = "—" if summary["mean_cost_usd"] is None else f"${summary['mean_cost_usd']:.5f}"

    return f"""<!DOCTYPE html>
<html lang="es">
<head>
  <meta charset="utf-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1"/>
  <title>ai-service · constantes vitales</title>
  <meta http-equiv="refresh" content="15"/>
  <style>
    :root {{
      --bg: #0f1419; --card: #1a2332; --ink: #e7ecf3; --muted: #8b9bb4;
      --ok: #3dd68c; --err: #ff6b6b; --line: #2a3548;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0; font-family: ui-sans-serif, system-ui, sans-serif;
      background: var(--bg); color: var(--ink);
    }}
    header {{ padding: 1.5rem 2rem 0.5rem; }}
    header p {{ color: var(--muted); margin: 0.3rem 0 0; }}
    h1 {{ margin: 0; font-size: 1.4rem; }}
    .grid {{
      display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
      gap: 1rem; padding: 1rem 2rem;
    }}
    .card {{
      background: var(--card); border: 1px solid var(--line);
      border-radius: 12px; padding: 1.1rem 1.2rem;
    }}
    .card .label {{ color: var(--muted); font-size: 0.75rem; text-transform: uppercase; letter-spacing: .04em; }}
    .card .value {{ font-size: 1.8rem; font-weight: 650; margin-top: 0.35rem; }}
    .card .hint {{ color: var(--muted); font-size: 0.8rem; margin-top: 0.25rem; }}
    table {{ width: calc(100% - 4rem); margin: 0 2rem 2rem; border-collapse: collapse; }}
    th, td {{ text-align: left; padding: 0.5rem 0.6rem; border-bottom: 1px solid var(--line); font-size: 0.85rem; }}
    th {{ color: var(--muted); font-weight: 500; }}
    td.ok {{ color: var(--ok); }} td.err {{ color: var(--err); }}
    td.empty {{ color: var(--muted); text-align: center; padding: 2rem; }}
    code {{ color: var(--muted); }}
    footer {{ color: var(--muted); padding: 0 2rem 2rem; font-size: 0.8rem; }}
  </style>
</head>
<body>
  <header>
    <h1>Constantes vitales del servicio IA</h1>
    <p>Latencia, coste y tasa de error de las peticiones de estimación en este proceso.
       El <code>/health</code> no llama al modelo: esa comprobación vive aquí.</p>
  </header>
  <section class="grid">
    <article class="card">
      <div class="label">Latencia media</div>
      <div class="value">{_fmt(summary["mean_latency_ms"], " ms")}</div>
      <div class="hint">{summary["n"]} peticiones en el anillo</div>
    </article>
    <article class="card">
      <div class="label">Latencia p95</div>
      <div class="value">{_fmt(summary["p95_latency_ms"], " ms")}</div>
      <div class="hint">El 5 % más lento</div>
    </article>
    <article class="card">
      <div class="label">Coste medio / petición</div>
      <div class="value">{mean_cost}</div>
      <div class="hint">Derivado del recuento de tokens</div>
    </article>
    <article class="card">
      <div class="label">Tasa de error</div>
      <div class="value">{error_pct}</div>
      <div class="hint">{summary.get("errors", 0)} respuestas no 2xx</div>
    </article>
  </section>
  <table>
    <thead>
      <tr>
        <th>Status</th><th>Latencia (ms)</th><th>Coste USD</th>
        <th>Tokens in/out</th><th>Ruta</th><th>Request</th>
      </tr>
    </thead>
    <tbody>
      {table_body}
    </tbody>
  </table>
  <footer>
    Anillo in-process (se vacía al reiniciar). Para el histórico duradero, Logfire
    con <code>LOGFIRE_TOKEN</code> — evento <code>estimate_request</code>.
    Recarga automática cada 15 s.
  </footer>
</body>
</html>
"""
