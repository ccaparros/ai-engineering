"""Render a static HTML dashboard from a golden-set report.

Complements the live panel at ``GET /api/v1/metrics/dashboard``: this one is
the laboratory result (quality + latency of a harness run), the live one is
the production vital signs.

Usage::

    uv run python eval/render_dashboard.py
    uv run python eval/render_dashboard.py --report eval/reports/latest.json
"""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path

REPORTS = Path(__file__).resolve().parent / "reports"


def render(report: dict) -> str:
    cases = report.get("cases") or []
    rows = []
    for case in cases:
        passed = case.get("passed")
        if passed is True:
            klass, mark = "ok", "ok"
        elif passed is False:
            klass, mark = "err", "FAIL"
        else:
            klass, mark = "skip", "—"
        rows.append(
            "<tr>"
            f"<td><code>{html.escape(str(case.get('id', '')))}</code></td>"
            f"<td>{html.escape(str(case.get('type', '')))}</td>"
            f"<td class='{klass}'>{mark}</td>"
            f"<td>{_fmt(case.get('predicted'))}</td>"
            f"<td>{_fmt(case.get('expected'))}</td>"
            f"<td>{_fmt(case.get('abs_error'))}</td>"
            f"<td>{_fmt(case.get('latency_ms'))}</td>"
            f"<td>{_fmt(case.get('estimated_cost_usd'))}</td>"
            "</tr>"
        )
    table = "\n".join(rows) or "<tr><td colspan='8'>Sin casos</td></tr>"
    rate = report.get("within_range_rate")
    mae = report.get("mean_absolute_error")
    mae_by_unit = report.get("mean_absolute_error_by_unit") or {}
    mae_label = _fmt(mae)
    if mae is None and mae_by_unit:
        mae_label = html.escape(
            ", ".join(f"{unit}: {value:.1f}" for unit, value in mae_by_unit.items())
        )
    latency = report.get("mean_latency_ms")
    abstention = report.get("abstention_correct")
    generated = html.escape(str(report.get("generated_at") or ""))
    base = html.escape(str(report.get("base_url") or ""))
    scored = report.get("n_passed", 0) + report.get("n_failed", 0)
    error_rate = (report.get("n_failed", 0) / scored) if scored else None
    costs = [
        float(c["estimated_cost_usd"]) for c in cases if c.get("estimated_cost_usd") is not None
    ]
    mean_cost = sum(costs) / len(costs) if costs else None
    latencies = sorted(float(c["latency_ms"]) for c in cases if c.get("latency_ms") is not None)
    p95 = None
    if latencies:
        p95_index = min(len(latencies) - 1, max(0, int(round(0.95 * (len(latencies) - 1)))))
        p95 = latencies[p95_index]

    return f"""<!DOCTYPE html>
<html lang="es">
<head>
  <meta charset="utf-8"/>
  <title>Golden set · informe</title>
  <style>
    :root {{ --bg:#0f1419; --card:#1a2332; --ink:#e7ecf3; --muted:#8b9bb4;
             --ok:#3dd68c; --err:#ff6b6b; --skip:#8b9bb4; --line:#2a3548; }}
    body {{ margin:0; font-family:ui-sans-serif,system-ui,sans-serif;
           background:var(--bg); color:var(--ink); }}
    header {{ padding:1.5rem 2rem 0.5rem; }}
    h1 {{ margin:0; font-size:1.4rem; }}
    header p {{ color:var(--muted); }}
    .grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(180px,1fr));
             gap:1rem; padding:1rem 2rem; }}
    .card {{ background:var(--card); border:1px solid var(--line);
            border-radius:12px; padding:1.1rem 1.2rem; }}
    .label {{ color:var(--muted); font-size:0.75rem; text-transform:uppercase; }}
    .value {{ font-size:1.7rem; font-weight:650; margin-top:0.3rem; }}
    table {{ width:calc(100% - 4rem); margin:0 2rem 2rem; border-collapse:collapse; }}
    th,td {{ text-align:left; padding:0.5rem 0.6rem; border-bottom:1px solid var(--line);
            font-size:0.85rem; }}
    th {{ color:var(--muted); font-weight:500; }}
    .ok {{ color:var(--ok); }} .err {{ color:var(--err); }} .skip {{ color:var(--skip); }}
    footer {{ color:var(--muted); padding:0 2rem 2rem; font-size:0.8rem; }}
  </style>
</head>
<body>
  <header>
    <h1>Informe del golden set</h1>
    <p>{generated} · {base}</p>
  </header>
  <section class="grid">
    <article class="card">
      <div class="label">Within-range rate</div>
      <div class="value">{_pct(rate)}</div>
    </article>
    <article class="card">
      <div class="label">MAE</div>
      <div class="value">{mae_label}</div>
    </article>
    <article class="card">
      <div class="label">Abstención correcta</div>
      <div class="value">{_bool(abstention)}</div>
    </article>
    <article class="card">
      <div class="label">Latencia media</div>
      <div class="value">{_ms(latency)}</div>
    </article>
    <article class="card">
      <div class="label">Latencia p95</div>
      <div class="value">{_ms(p95)}</div>
    </article>
    <article class="card">
      <div class="label">Coste medio / petición</div>
      <div class="value">{_cost(mean_cost)}</div>
    </article>
    <article class="card">
      <div class="label">Casos fallidos</div>
      <div class="value">{_pct(error_rate)}</div>
    </article>
  </section>
  <table>
    <thead>
      <tr>
        <th>Caso</th><th>Tipo</th><th>Pass</th><th>Predicho</th>
        <th>Esperado</th><th>Error abs.</th><th>Latencia</th><th>Coste USD</th>
      </tr>
    </thead>
    <tbody>{table}</tbody>
  </table>
  <footer>
    Laboratorio (harness). Las constantes vitales de producción están en
    <code>GET /api/v1/metrics/dashboard</code>.
  </footer>
</body>
</html>
"""


def _fmt(value: object) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.1f}" if abs(value) >= 1 else f"{value:.4f}"
    return html.escape(str(value))


def _pct(value: object) -> str:
    if value is None:
        return "—"
    return f"{float(value) * 100:.0f}%"


def _bool(value: object) -> str:
    if value is None:
        return "—"
    return "sí" if value else "no"


def _ms(value: object) -> str:
    if value is None:
        return "—"
    return f"{float(value):.0f} ms"


def _cost(value: object) -> str:
    if value is None:
        return "—"
    return f"${float(value):.4f}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", type=Path, default=REPORTS / "latest.json")
    parser.add_argument("--out", type=Path, default=REPORTS / "dashboard.html")
    args = parser.parse_args()
    report = json.loads(args.report.read_text(encoding="utf-8"))
    args.out.write_text(render(report), encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
