import uuid
from typing import Any

from fastapi import APIRouter, Depends, File, Request, UploadFile
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings, get_settings
from app.core.security import get_current_user_stub
from app.db.session import get_db
from app.integrations import get_model_router
from app.integrations.model_router import ModelRouter
from app.schemas.document import (
    DocumentParseSummary,
    DocumentRetrieveEnvelope,
    DocumentRetrieveRequest,
    DocumentRetrieveResponse,
    DocumentUploadEnvelope,
    DocumentUploadResponse,
)
from app.services.documents.ingestion import DocumentIngestionService
from app.services.documents.retrieval import SemanticRetrievalService

router = APIRouter()


@router.post("/upload", response_model=DocumentUploadEnvelope)
async def upload_document(
    request: Request,
    file: UploadFile = File(...),
    db: AsyncSession = Depends(get_db),
    user_id_str: str = Depends(get_current_user_stub),
    settings: Settings = Depends(get_settings),
    model_router: ModelRouter = Depends(get_model_router),
) -> Any:
    """
    Securely upload and parse a supported research document into semantic sections.
    """
    user_id = uuid.UUID(user_id_str)
    ingestion_service = DocumentIngestionService(settings=settings, model_router=model_router)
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


@router.post("/retrieve", response_model=DocumentRetrieveEnvelope)
async def retrieve_document_sections(
    request: Request,
    payload: DocumentRetrieveRequest,
    db: AsyncSession = Depends(get_db),
    user_id_str: str = Depends(get_current_user_stub),
    model_router: ModelRouter = Depends(get_model_router),
) -> Any:
    """
    Retrieves top semantic section matches across embedded document sections.
    """
    user_id = uuid.UUID(user_id_str)
    retrieval_service = SemanticRetrievalService(model_router=model_router)
    matches = await retrieval_service.retrieve(
        db=db,
        user_id=user_id,
        query=payload.query,
        top_k=payload.top_k,
        document_id=payload.document_id,
        section_type=payload.section_type,
    )
    
    from app.schemas.document import RetrievedSection
    mapped_matches = [
        RetrievedSection(
            section_text=m.section_text,
            similarity_score=m.similarity_score,
            document_source=m.document_source,
            section_type=m.section_type
        )
        for m in matches
    ]
    
    return DocumentRetrieveEnvelope(
        data=DocumentRetrieveResponse(matches=mapped_matches),
        request_id=request.headers.get("X-Request-ID"),
    )
