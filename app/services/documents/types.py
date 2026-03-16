import uuid
from dataclasses import dataclass
from enum import StrEnum


class DocumentType(StrEnum):
    PDF = "pdf"
    DOCX = "docx"
    CSV = "csv"
    EXCEL = "excel"


@dataclass(slots=True)
class ParsedTextBlock:
    text: str
    page_reference: int | None
    is_heading: bool = False


@dataclass(slots=True)
class ParsedDocument:
    document_type: DocumentType
    page_count: int | None
    page_boundaries: list[int]
    text_blocks: list[ParsedTextBlock]
    paragraphs: list[ParsedTextBlock]
    headings: list[ParsedTextBlock]


@dataclass(slots=True)
class SemanticSectionData:
    section_type: str
    section_order: int
    page_reference: int | None
    raw_text: str


@dataclass(slots=True)
class IngestionResult:
    document_id: uuid.UUID
    detected_file_type: str
    page_count: int | None
    heading_count: int
    paragraph_count: int
    text_block_count: int
    section_count: int


@dataclass(slots=True)
class RetrievedSemanticSection:
    section_text: str
    similarity_score: float
    document_source: str
    section_type: str
