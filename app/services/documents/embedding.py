import uuid

import structlog
from sqlalchemy import delete
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.embedding import EXPECTED_EMBEDDING_DIMENSION, MAX_EMBEDDING_TEXT_CHARS
from app.core.exceptions import AppError, InternalError
from app.integrations.model_router import ModelRouter
from app.models.document import Document
from app.models.document_section import DocumentSection
from app.models.document_section_embedding import DocumentSectionEmbedding

logger = structlog.get_logger()


class DocumentEmbeddingService:
    """
    Generates and persists semantic section embeddings using the centralized model router.
    """

    def __init__(self, model_router: ModelRouter) -> None:
        self.model_router = model_router

    async def embed_sections(
        self,
        db: AsyncSession,
        document: Document,
        sections: list[DocumentSection],
    ) -> None:
        if not sections:
            raise InternalError("No semantic sections available for embedding.")
        section_ids = [section.id for section in sections]
        if len(set(section_ids)) != len(section_ids):
            raise InternalError(
                "Duplicate section identifiers detected during embedding persistence.",
                details={"document_id": str(document.id)},
            )

        try:
            await db.execute(
                delete(DocumentSectionEmbedding).where(DocumentSectionEmbedding.section_id.in_(section_ids))
            )

            for section in sections:
                embedding = await self.model_router.embed(
                    text=self._build_embedding_text(section.section_type, section.raw_text),
                    role="embedding",
                )
                self._validate_embedding_dimensions(
                    embedding=embedding,
                    document_id=document.id,
                    section_id=section.id,
                )
                db.add(
                    DocumentSectionEmbedding(
                        section_id=section.id,
                        document_id=document.id,
                        embedding=embedding,
                        section_type=section.section_type,
                        section_order=section.section_order,
                    )
                )

            document.status = "embedded"
            await db.commit()
        except AppError as exc:
            await db.rollback()
            await self._mark_document_failed(db, document.id)
            logger.error("document_embedding_failed", document_id=str(document.id), error=str(exc))
            raise
        except Exception as exc:
            await db.rollback()
            await self._mark_document_failed(db, document.id)
            logger.error("document_embedding_failed", document_id=str(document.id), error=str(exc))
            raise InternalError("Embedding generation failed for this document.") from exc

    async def _mark_document_failed(self, db: AsyncSession, document_id: uuid.UUID) -> None:
        try:
            document = await db.get(Document, document_id)
            if document is None:
                return
            document.status = "failed"
            await db.commit()
        except Exception as status_exc:
            await db.rollback()
            logger.warning(
                "document_status_update_failed",
                document_id=str(document_id),
                error=str(status_exc),
            )

    def _validate_embedding_dimensions(
        self,
        embedding: list[float],
        document_id: uuid.UUID,
        section_id: uuid.UUID,
    ) -> None:
        if len(embedding) != EXPECTED_EMBEDDING_DIMENSION:
            raise InternalError(
                "Embedding dimension mismatch; refusing to persist section embedding.",
                details={
                    "document_id": str(document_id),
                    "section_id": str(section_id),
                    "expected_dimension": EXPECTED_EMBEDDING_DIMENSION,
                    "actual_dimension": len(embedding),
                },
            )

    def _build_embedding_text(self, section_type: str, raw_text: str) -> str:
        heading = f"Section: {section_type}\n"
        available_text_chars = max(0, MAX_EMBEDDING_TEXT_CHARS - len(heading))
        cleaned_text = raw_text.strip()
        if len(cleaned_text) > available_text_chars:
            cleaned_text = cleaned_text[:available_text_chars]
        return f"{heading}{cleaned_text}"
