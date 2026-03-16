import math
import os
import uuid

from sqlalchemy import Select, select, text
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings, get_settings
from app.core.embedding import EXPECTED_EMBEDDING_DIMENSION, MAX_RETRIEVAL_TOP_K
from app.core.exceptions import InternalError
from app.integrations.model_router import ModelRouter
from app.models.document import Document
from app.models.document_section import DocumentSection
from app.models.document_section_embedding import DocumentSectionEmbedding
from app.services.documents.types import RetrievedSemanticSection


class SemanticRetrievalService:
    """
    Metadata-aware semantic retrieval over document section embeddings.
    """

    def __init__(self, model_router: ModelRouter, settings: Settings | None = None) -> None:
        self.model_router = model_router
        self.settings = settings or get_settings()

    async def retrieve(
        self,
        db: AsyncSession,
        user_id: uuid.UUID,
        query: str,
        top_k: int = 5,
        document_id: uuid.UUID | None = None,
        section_type: str | None = None,
    ) -> list[RetrievedSemanticSection]:
        bounded_top_k = self._bounded_top_k(top_k)
        query_embedding = await self.model_router.embed(text=query.strip(), role="embedding")
        self._validate_embedding_dimension(query_embedding, source="query_embedding")
        dialect_name = db.bind.dialect.name if db.bind is not None else ""
        supports_pgvector = await self._supports_postgres_pgvector(db, dialect_name=dialect_name)

        if supports_pgvector:
            return await self._retrieve_postgres(
                db=db,
                user_id=user_id,
                query_embedding=query_embedding,
                top_k=bounded_top_k,
                document_id=document_id,
                section_type=section_type,
            )

        if not self._allow_python_fallback():
            raise InternalError(
                "Python semantic retrieval fallback is disabled outside development/test. "
                "Use PostgreSQL with pgvector.",
                details={
                    "database_dialect": dialect_name or "unknown",
                    "environment": self.settings.ENVIRONMENT,
                },
            )

        return await self._retrieve_python_fallback(
            db=db,
            user_id=user_id,
            query_embedding=query_embedding,
            top_k=bounded_top_k,
            document_id=document_id,
            section_type=section_type,
        )

    async def _retrieve_postgres(
        self,
        db: AsyncSession,
        user_id: uuid.UUID,
        query_embedding: list[float],
        top_k: int,
        document_id: uuid.UUID | None,
        section_type: str | None,
    ) -> list[RetrievedSemanticSection]:
        distance_expr = DocumentSectionEmbedding.embedding.cosine_distance(query_embedding)
        cosine_similarity_expr = (1 - distance_expr).label("cosine_similarity")
        stmt = (
            select(
                DocumentSection.raw_text,
                cosine_similarity_expr,
                Document.filename,
                DocumentSectionEmbedding.section_type,
            )
            .join(DocumentSection, DocumentSectionEmbedding.section_id == DocumentSection.id)
            .join(Document, DocumentSectionEmbedding.document_id == Document.id)
            .where(Document.user_id == user_id)
        )
        stmt = self._apply_filters(stmt, document_id, section_type).order_by(distance_expr).limit(top_k)
        result = await db.execute(stmt)
        rows = result.all()
        return [
            RetrievedSemanticSection(
                section_text=row.raw_text,
                similarity_score=self._normalize_similarity(float(row.cosine_similarity)),
                document_source=row.filename,
                section_type=row.section_type,
            )
            for row in rows
        ]

    async def _retrieve_python_fallback(
        self,
        db: AsyncSession,
        user_id: uuid.UUID,
        query_embedding: list[float],
        top_k: int,
        document_id: uuid.UUID | None,
        section_type: str | None,
    ) -> list[RetrievedSemanticSection]:
        stmt = (
            select(
                DocumentSection.raw_text,
                DocumentSectionEmbedding.embedding,
                DocumentSectionEmbedding.section_id,
                Document.filename,
                DocumentSectionEmbedding.section_type,
            )
            .join(DocumentSection, DocumentSectionEmbedding.section_id == DocumentSection.id)
            .join(Document, DocumentSectionEmbedding.document_id == Document.id)
            .where(Document.user_id == user_id)
        )
        stmt = self._apply_filters(stmt, document_id, section_type)
        result = await db.execute(stmt)
        rows = result.all()

        scored: list[RetrievedSemanticSection] = []
        for row in rows:
            self._validate_embedding_dimension(row.embedding, source=f"section:{row.section_id}")
            score = self._cosine_similarity(query_embedding, row.embedding)
            scored.append(
                RetrievedSemanticSection(
                    section_text=row.raw_text,
                    similarity_score=self._normalize_similarity(score),
                    document_source=row.filename,
                    section_type=row.section_type,
                )
            )

        scored.sort(key=lambda item: item.similarity_score, reverse=True)
        return scored[:top_k]

    def _apply_filters(
        self,
        stmt: Select,
        document_id: uuid.UUID | None,
        section_type: str | None,
    ) -> Select:
        if document_id is not None:
            stmt = stmt.where(Document.id == document_id)
        if section_type:
            stmt = stmt.where(DocumentSectionEmbedding.section_type == section_type)
        return stmt

    def _cosine_similarity(self, left: list[float], right: list[float]) -> float:
        if not left or not right or len(left) != len(right):
            return 0.0

        dot_product = sum(a * b for a, b in zip(left, right, strict=False))
        left_norm = math.sqrt(sum(a * a for a in left))
        right_norm = math.sqrt(sum(b * b for b in right))
        if left_norm == 0 or right_norm == 0:
            return 0.0
        return dot_product / (left_norm * right_norm)

    def _normalize_similarity(self, cosine_similarity: float) -> float:
        normalized = (cosine_similarity + 1.0) / 2.0
        return round(min(1.0, max(0.0, normalized)), 6)

    def _bounded_top_k(self, top_k: int) -> int:
        return max(1, min(top_k, MAX_RETRIEVAL_TOP_K))

    def _validate_embedding_dimension(self, embedding: list[float], source: str) -> None:
        if len(embedding) != EXPECTED_EMBEDDING_DIMENSION:
            raise InternalError(
                "Embedding dimension mismatch detected during retrieval.",
                details={
                    "source": source,
                    "expected_dimension": EXPECTED_EMBEDDING_DIMENSION,
                    "actual_dimension": len(embedding),
                },
            )

    def _allow_python_fallback(self) -> bool:
        return self.settings.ENVIRONMENT == "development" or "PYTEST_CURRENT_TEST" in os.environ

    async def _supports_postgres_pgvector(self, db: AsyncSession, dialect_name: str) -> bool:
        if dialect_name != "postgresql":
            return False
        if not hasattr(DocumentSectionEmbedding.embedding, "cosine_distance"):
            return False

        try:
            extension_stmt = text("SELECT EXISTS (SELECT 1 FROM pg_extension WHERE extname = 'vector')")
            extension_result = await db.execute(extension_stmt)
            return bool(extension_result.scalar())
        except Exception:
            return False
