import uuid

from pydantic import BaseModel, Field

from app.core.embedding import MAX_RETRIEVAL_TOP_K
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


class DocumentRetrieveRequest(BaseModel):
    """Semantic retrieval query payload."""

    query: str = Field(..., min_length=1, description="Natural-language retrieval query.")
    top_k: int = Field(
        default=5,
        ge=1,
        le=MAX_RETRIEVAL_TOP_K,
        description="Maximum number of matches to return.",
    )
    document_id: uuid.UUID | None = Field(default=None, description="Optional document-level filter.")
    section_type: str | None = Field(default=None, description="Optional semantic section filter.")


class RetrievedSection(BaseModel):
    """One semantically matched section."""

    section_text: str
    similarity_score: float
    document_source: str
    section_type: str


class DocumentRetrieveResponse(BaseModel):
    """Response payload for semantic retrieval."""

    matches: list[RetrievedSection]


class DocumentRetrieveEnvelope(SuccessResponse[DocumentRetrieveResponse]):
    """Standard success envelope for retrieval."""
