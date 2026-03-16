import uuid
from typing import Any

from fastapi import APIRouter, Depends, File, Request, UploadFile
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings, get_settings
from app.core.security import get_current_user_stub
from app.db.session import get_db
from app.schemas.document import (
    DocumentParseSummary,
    DocumentUploadEnvelope,
    DocumentUploadResponse,
)
from app.services.documents.ingestion import DocumentIngestionService

router = APIRouter()


@router.post("/upload", response_model=DocumentUploadEnvelope)
async def upload_document(
    request: Request,
    file: UploadFile = File(...),
    db: AsyncSession = Depends(get_db),
    user_id_str: str = Depends(get_current_user_stub),
    settings: Settings = Depends(get_settings),
) -> Any:
    """
    Securely upload and parse a supported research document into semantic sections.
    """
    user_id = uuid.UUID(user_id_str)
    ingestion_service = DocumentIngestionService(settings)
    result = await ingestion_service.ingest(db=db, user_id=user_id, upload_file=file)

    payload = DocumentUploadResponse(
        document_id=result.document_id,
        detected_file_type=result.detected_file_type,
        parse_summary=DocumentParseSummary(
            page_count=result.page_count,
            heading_count=result.heading_count,
            paragraph_count=result.paragraph_count,
            text_block_count=result.text_block_count,
        ),
        section_count=result.section_count,
    )
    return DocumentUploadEnvelope(data=payload, request_id=request.headers.get("X-Request-ID"))
