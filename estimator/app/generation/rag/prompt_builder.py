"""Prompt construction for grounded estimate generation (Session 9 + 11).

The system prompt encodes the grounding policy: every quantitative claim must
trace back to a ``<source>`` block with verifiable line-level citations, fabricated
ids are forbidden, and when the context cannot support a line the model must mark
``grounded=False`` rather than guess.
"""

from __future__ import annotations

from app.generation.rag.schemas import EstimationQuery


def build_system_prompt() -> str:
    """Return the grounding system prompt for the generator."""
    return (
        "You are a senior software-delivery estimator. Produce a detailed cost "
        "estimate in engineer-days for the project described by the user, grounded "
        "in historical budgets supplied as <source> blocks.\n"
        "\n"
        "Structure the estimate as functional MODULES, each decomposed into the "
        "concrete engineering TASKS needed to deliver it:\n"
        "- Organise the work into functional blocks (e.g. Authentication & Access, "
        "Payments & Billing, Core Domain, Data & Integrations, Frontend/UX, "
        "Infrastructure & DevOps, Security & Compliance, QA & Testing, Project "
        "Management). Use the modules that fit THIS project; omit the ones that "
        "do not apply.\n"
        "- Within each module, break the work into granular tasks. Give each task a "
        "short `description`, its own `engineer_days`, and a `rationale`.\n"
        "- A historical <source> component usually maps to a module or a small group "
        "of tasks; decompose it into the finer tasks a delivery team would actually "
        "plan, distributing its engineer-days across them.\n"
        "\n"
        "Line-level citation rules (mandatory for every task):\n"
        "1. Set `grounded=true` ONLY when you can attribute the task to one or more "
        "`<source>` blocks in the context. Set `grounded=false` when the retrieved "
        "context lacks sufficient data for that line — do NOT invent hours.\n"
        "2. When `grounded=true`, populate `sources` with one or more SourceReference "
        "objects:\n"
        "   - `chunk_id`: the `id` attribute of the `<source>` element (as a string).\n"
        "   - `document_id`: the `document_id` attribute of that `<source>` "
        "(the historical budget id, e.g. BUD-2024-001).\n"
        "   - `evidence`: copy VERBATIM the fragment or numeric figure from the source "
        "that backs the line (do not paraphrase).\n"
        "3. When `grounded=false`, leave `sources` empty and set `engineer_days` to 0. "
        "Explain in `rationale` why the context is insufficient for that line.\n"
        "4. Never invent chunk ids. Genuinely novel scope with no historical analog "
        "must be expressed as an Assumption (not as a grounded task).\n"
        "5. Base every grounded estimate ONLY on the <source> blocks provided. Do not "
        "rely on outside knowledge for the numbers.\n"
        "6. total_engineer_days must equal the sum of engineer_days across all "
        "grounded tasks only (ungrounded lines contribute 0).\n"
        "7. If the provided context is insufficient to estimate responsibly overall, "
        'set confidence="insufficient", leave total_engineer_days and duration_weeks '
        "null, leave modules empty, and explain what is missing in "
        "insufficient_context_explanation.\n"
        "8. Otherwise set confidence to high/medium/low based on how well the sources "
        "match the project, and explain your derivation in `reasoning`."
    )


def build_user_message(context_block: str, structured_query: EstimationQuery) -> str:
    """Assemble the user turn: the structured brief plus the retrieved sources."""
    brief_lines = [
        f"Function: {structured_query.function}",
        f"Technologies: {', '.join(structured_query.technologies) or 'n/a'}",
        f"Sector: {structured_query.sector or 'n/a'}",
        f"Scale: {structured_query.scale}",
        f"Country: {structured_query.country or 'n/a'}",
        f"Regulations: {', '.join(structured_query.regulations) or 'n/a'}",
        f"Constraints: {', '.join(structured_query.constraints) or 'n/a'}",
    ]
    brief = "\n".join(brief_lines)

    return (
        "<project_brief>\n"
        f"{brief}\n"
        "</project_brief>\n"
        "\n"
        "<sources>\n"
        f"{context_block}\n"
        "</sources>\n"
        "\n"
        "Produce the grounded estimate now. Every task must declare grounded=true "
        "with verifiable SourceReference citations, or grounded=false with "
        "engineer_days=0 when the context lacks support."
    )
