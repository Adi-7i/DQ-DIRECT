import uuid
from typing import TYPE_CHECKING

from sqlalchemy import BigInteger, CheckConstraint, ForeignKey, Index, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base
from app.db.mixins import TimestampMixin, UUIDPrimaryKeyMixin

if TYPE_CHECKING:
    from app.models.document_section import DocumentSection
    from app.models.document_section_embedding import DocumentSectionEmbedding
    from app.models.user import User


class Document(Base, UUIDPrimaryKeyMixin, TimestampMixin):
    """
    Uploaded research-grade document persisted for semantic parsing and structuring.
    """

    user_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("user.id", ondelete="CASCADE"), nullable=False)
    filename: Mapped[str] = mapped_column(String(255), nullable=False)
    file_type: Mapped[str] = mapped_column(String(32), nullable=False)
    file_size: Mapped[int] = mapped_column(BigInteger, nullable=False)
    page_count: Mapped[int | None] = mapped_column(Integer, nullable=True)
    status: Mapped[str] = mapped_column(String(20), default="uploaded", nullable=False)
    storage_path: Mapped[str] = mapped_column(Text, nullable=False)

    user: Mapped["User"] = relationship("User", back_populates="documents")
    sections: Mapped[list["DocumentSection"]] = relationship(
        "DocumentSection",
        back_populates="document",
        cascade="all, delete-orphan",
    )
    section_embeddings: Mapped[list["DocumentSectionEmbedding"]] = relationship(
        "DocumentSectionEmbedding",
        back_populates="document",
        cascade="all, delete-orphan",
    )

    __table_args__ = (
        CheckConstraint("status IN ('uploaded', 'parsed', 'embedded', 'failed')", name="ck_document_status"),
        Index("ix_document_user_created", "user_id", "created_at"),
    )
