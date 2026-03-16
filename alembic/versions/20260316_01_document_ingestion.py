"""phase4_step1_document_ingestion

Revision ID: 20260316_01
Revises:
Create Date: 2026-03-16 12:45:00.000000
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

# revision identifiers, used by Alembic.
revision: str = "20260316_01"
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "document",
        sa.Column("user_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("filename", sa.String(length=255), nullable=False),
        sa.Column("file_type", sa.String(length=32), nullable=False),
        sa.Column("file_size", sa.BigInteger(), nullable=False),
        sa.Column("page_count", sa.Integer(), nullable=True),
        sa.Column("storage_path", sa.Text(), nullable=False),
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.ForeignKeyConstraint(["user_id"], ["user.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_document_id", "document", ["id"], unique=False)
    op.create_index("ix_document_user_created", "document", ["user_id", "created_at"], unique=False)

    op.create_table(
        "document_section",
        sa.Column("document_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("section_type", sa.String(length=64), nullable=False),
        sa.Column("section_order", sa.Integer(), nullable=False),
        sa.Column("page_reference", sa.Integer(), nullable=True),
        sa.Column("raw_text", sa.Text(), nullable=False),
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.ForeignKeyConstraint(["document_id"], ["document.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_document_section_id", "document_section", ["id"], unique=False)
    op.create_index(
        "ix_document_section_document_order",
        "document_section",
        ["document_id", "section_order"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index("ix_document_section_document_order", table_name="document_section")
    op.drop_index("ix_document_section_id", table_name="document_section")
    op.drop_table("document_section")
    op.drop_index("ix_document_user_created", table_name="document")
    op.drop_index("ix_document_id", table_name="document")
    op.drop_table("document")
