"""phase4_step2_embeddings_pgvector_foundation

Revision ID: 20260316_03
Revises: 20260316_02
Create Date: 2026-03-16 14:05:00.000000
"""

from collections.abc import Sequence

import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "20260316_03"
down_revision: str | None = "20260316_02"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


class Vector1536(sa.types.UserDefinedType):
    def get_col_spec(self, **kwargs: object) -> str:
        return "vector(1536)"


def upgrade() -> None:
    bind = op.get_bind()
    is_postgres = bind.dialect.name == "postgresql"

    if is_postgres:
        op.execute("CREATE EXTENSION IF NOT EXISTS vector")

    op.drop_constraint("ck_document_status", "document", type_="check")
    op.create_check_constraint(
        "ck_document_status",
        "document",
        "status IN ('uploaded', 'parsed', 'embedded', 'failed')",
    )

    embedding_type: sa.types.TypeEngine[object]
    if is_postgres:
        embedding_type = Vector1536()
    else:
        embedding_type = sa.JSON()

    op.create_table(
        "document_section_embedding",
        sa.Column("section_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("document_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("embedding", embedding_type, nullable=False),
        sa.Column("section_type", sa.String(length=64), nullable=False),
        sa.Column("section_order", sa.Integer(), nullable=False),
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.ForeignKeyConstraint(["document_id"], ["document.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["section_id"], ["document_section.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("section_id", name="uq_document_section_embedding_section_id"),
    )
    op.create_index("ix_document_section_embedding_id", "document_section_embedding", ["id"], unique=False)
    op.create_index(
        "ix_document_section_embedding_document_order",
        "document_section_embedding",
        ["document_id", "section_order"],
        unique=False,
    )
    op.create_index(
        "ix_document_section_embedding_document_section_type",
        "document_section_embedding",
        ["document_id", "section_type"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index("ix_document_section_embedding_document_section_type", table_name="document_section_embedding")
    op.drop_index("ix_document_section_embedding_document_order", table_name="document_section_embedding")
    op.drop_index("ix_document_section_embedding_id", table_name="document_section_embedding")
    op.drop_table("document_section_embedding")

    op.drop_constraint("ck_document_status", "document", type_="check")
    op.create_check_constraint(
        "ck_document_status",
        "document",
        "status IN ('uploaded', 'parsed', 'failed')",
    )
