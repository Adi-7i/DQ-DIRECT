import uuid
from typing import TYPE_CHECKING

from sqlalchemy import Float, ForeignKey, Index, String, Text, JSON
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

PG_JSONB = JSON().with_variant(JSONB, "postgresql")

if TYPE_CHECKING:
    pass

from app.db.base import Base
from app.db.mixins import TimestampMixin, UUIDPrimaryKeyMixin


class ResearchSource(Base, UUIDPrimaryKeyMixin, TimestampMixin):
    """
    Persists individual source URLs discovered during a research run,
    including extracted snippets, relevance scores, and embeddings.
    """

    research_query_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("research_query.id", ondelete="CASCADE"), nullable=False)
    url: Mapped[str] = mapped_column(Text, nullable=False)
    title: Mapped[str | None] = mapped_column(String(500), nullable=True)
    snippet: Mapped[str | None] = mapped_column(Text, nullable=True)
    relevance_score: Mapped[float | None] = mapped_column(Float, nullable=True)

    # Store embedding as a JSONB list of floats for now (no pgvector in Phase 2)
    embedding: Mapped[list[float] | None] = mapped_column(PG_JSONB, nullable=True)

    # Note: Phase 1 ResearchQuery does not have a back_populates for this yet.
    # We may add it to ResearchQuery if bidirectional access is needed, but for now
    # unilateral access is sufficient.

    __table_args__ = (
        Index("ix_research_source_query_id", "research_query_id"),
    )
