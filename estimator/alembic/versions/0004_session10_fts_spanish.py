"""Session 10 — switch full-text search configuration from english to spanish.

Revision ID: 0004_session10_fts_spanish
Revises: 0003_session10_fts
Create Date: 2026-06-25 00:00:00

The exercise statement says the budgets dataset is in Spanish. The shipped
corpus (``data/budgets_sample.json``) happens to be in English, but the
professor explicitly asks for ``spanish`` regconfig — we honour that.

Because Postgres does not allow ALTER-ing a GENERATED expression, this
migration drops the column and its GIN index, then re-adds both with the
``spanish`` text-search configuration. The data is re-derived from ``content``
automatically (STORED generated column).

The two call sites that must stay in sync (``plainto_tsquery`` in the repository
and the ``Computed`` expression in the ORM model) are updated in the same commit.
"""

from __future__ import annotations

from typing import Sequence, Union

from alembic import op

revision: str = "0004_session10_fts_spanish"
down_revision: Union[str, None] = "0003_session10_fts"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.drop_index("ix_chunks_content_tsv", table_name="chunks")
    op.drop_column("chunks", "content_tsv")
    op.execute(
        "ALTER TABLE chunks ADD COLUMN content_tsv tsvector "
        "GENERATED ALWAYS AS (to_tsvector('spanish', content)) STORED"
    )
    op.create_index(
        "ix_chunks_content_tsv",
        "chunks",
        ["content_tsv"],
        postgresql_using="gin",
    )


def downgrade() -> None:
    op.drop_index("ix_chunks_content_tsv", table_name="chunks")
    op.drop_column("chunks", "content_tsv")
    op.execute(
        "ALTER TABLE chunks ADD COLUMN content_tsv tsvector "
        "GENERATED ALWAYS AS (to_tsvector('english', content)) STORED"
    )
    op.create_index(
        "ix_chunks_content_tsv",
        "chunks",
        ["content_tsv"],
        postgresql_using="gin",
    )
