import uuid
from typing import Any, TYPE_CHECKING

from sqlalchemy import ForeignKey, Index, String, Text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

if TYPE_CHECKING:
    from app.models.user import User
    from app.models.report import Report

from app.db.base import Base
from app.db.mixins import TimestampMixin, UUIDPrimaryKeyMixin


class ResearchQuery(Base, UUIDPrimaryKeyMixin, TimestampMixin):
    """
    Represents an overarching research target initiated by a user.
    """

    user_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("user.id", ondelete="CASCADE"), nullable=False)
    query_text: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(String(50), default="PENDING", nullable=False)
    parameters: Mapped[dict[str, Any] | None] = mapped_column(JSONB, nullable=True)
    result_summary: Mapped[str | None] = mapped_column(Text, nullable=True)

    user: Mapped["User"] = relationship("User", back_populates="research_queries")
    reports: Mapped[list["Report"]] = relationship("Report", back_populates="research_query", cascade="all, delete-orphan")

    __table_args__ = (
        Index("ix_research_query_user_status", "user_id", "status"),
    )
