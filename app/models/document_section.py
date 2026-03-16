import uuid
from typing import TYPE_CHECKING

from sqlalchemy import ForeignKey, Index, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base
from app.db.mixins import TimestampMixin, UUIDPrimaryKeyMixin

if TYPE_CHECKING:
    from app.models.document import Document
    from app.models.document_section_embedding import DocumentSectionEmbedding


class DocumentSection(Base, UUIDPrimaryKeyMixin, TimestampMixin):
    """
    Semantic section extracted from a parsed document.
    """

    document_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("document.id", ondelete="CASCADE"), nullable=False)
    section_type: Mapped[str] = mapped_column(String(64), nullable=False)
    section_order: Mapped[int] = mapped_column(Integer, nullable=False)
    page_reference: Mapped[int | None] = mapped_column(Integer, nullable=True)
    raw_text: Mapped[str] = mapped_column(Text, nullable=False)

    document: Mapped["Document"] = relationship("Document", back_populates="sections")
    embedding: Mapped["DocumentSectionEmbedding | None"] = relationship(
        "DocumentSectionEmbedding",
        back_populates="section",
        cascade="all, delete-orphan",
        uselist=False,
    )

    __table_args__ = (
        Index("ix_document_section_document_order", "document_id", "section_order"),
    )
