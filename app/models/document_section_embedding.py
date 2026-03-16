import uuid
from typing import TYPE_CHECKING

from pgvector.sqlalchemy import Vector
from sqlalchemy import JSON, ForeignKey, Index, Integer, String, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.core.embedding import EXPECTED_EMBEDDING_DIMENSION
from app.db.base import Base
from app.db.mixins import TimestampMixin, UUIDPrimaryKeyMixin

if TYPE_CHECKING:
    from app.models.document import Document
    from app.models.document_section import DocumentSection

VECTOR_TYPE = Vector(EXPECTED_EMBEDDING_DIMENSION).with_variant(JSON(), "sqlite")


class DocumentSectionEmbedding(Base, UUIDPrimaryKeyMixin, TimestampMixin):
    """
    Dedicated vector-store row for a semantic section.
    """

    section_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("document_section.id", ondelete="CASCADE"),
        nullable=False,
    )
    document_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("document.id", ondelete="CASCADE"), nullable=False)
    embedding: Mapped[list[float]] = mapped_column(VECTOR_TYPE, nullable=False)
    section_type: Mapped[str] = mapped_column(String(64), nullable=False)
    section_order: Mapped[int] = mapped_column(Integer, nullable=False)

    section: Mapped["DocumentSection"] = relationship("DocumentSection", back_populates="embedding")
    document: Mapped["Document"] = relationship("Document", back_populates="section_embeddings")

    __table_args__ = (
        UniqueConstraint("section_id", name="uq_document_section_embedding_section_id"),
        Index("ix_document_section_embedding_document_order", "document_id", "section_order"),
        Index("ix_document_section_embedding_document_section_type", "document_id", "section_type"),
    )
