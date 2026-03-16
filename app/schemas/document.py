import uuid

from pydantic import BaseModel, Field

from app.schemas.common import SuccessResponse


class DocumentParseSummary(BaseModel):
    """Basic parser telemetry returned from the upload endpoint."""

    page_count: int | None = Field(default=None, description="Total pages if available.")
    heading_count: int = Field(..., ge=0)
    paragraph_count: int = Field(..., ge=0)
    text_block_count: int = Field(..., ge=0)


class DocumentUploadResponse(BaseModel):
    """Response payload for document ingestion."""

    document_id: uuid.UUID
    detected_file_type: str
    parse_summary: DocumentParseSummary
    section_count: int = Field(..., ge=0)


class DocumentUploadEnvelope(SuccessResponse[DocumentUploadResponse]):
    """Standard success envelope for document upload."""

