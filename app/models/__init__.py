"""
Re-exports all SQLAlchemy models so that Alembic's env.py can automatically
discover them via `from app.models import Base` without missing any table definitions.
"""
from app.db.base import Base
from app.models.document import Document
from app.models.document_section import DocumentSection
from app.models.document_section_embedding import DocumentSectionEmbedding
from app.models.report import Report
from app.models.research_query import ResearchQuery
from app.models.research_source import ResearchSource
from app.models.session import UserSession
from app.models.user import User

__all__ = [
    "Base",
    "User",
    "UserSession",
    "ResearchQuery",
    "Report",
    "ResearchSource",
    "Document",
    "DocumentSection",
    "DocumentSectionEmbedding",
]
