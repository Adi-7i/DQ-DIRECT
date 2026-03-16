"""phase4_step1_document_status_hardening

Revision ID: 20260316_02
Revises: 20260316_01
Create Date: 2026-03-16 13:05:00.000000
"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "20260316_02"
down_revision: str | None = "20260316_01"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "document",
        sa.Column(
            "status",
            sa.String(length=20),
            server_default=sa.text("'uploaded'"),
            nullable=False,
        ),
    )
    op.create_check_constraint(
        "ck_document_status",
        "document",
        "status IN ('uploaded', 'parsed', 'failed')",
    )


def downgrade() -> None:
    op.drop_constraint("ck_document_status", "document", type_="check")
    op.drop_column("document", "status")
