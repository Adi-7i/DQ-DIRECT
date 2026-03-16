from pathlib import Path

from app.services.documents.parsers.base import BaseDocumentParser, ParserError
from app.services.documents.types import DocumentType, ParsedDocument, ParsedTextBlock


class DOCXDocumentParser(BaseDocumentParser):
    """Parses DOCX documents using paragraph/style structure."""

    def parse(self, file_path: Path) -> ParsedDocument:
        try:
            from docx import Document
        except ImportError as exc:
            raise RuntimeError("python-docx is required for DOCX ingestion.") from exc

        try:
            docx_document = Document(file_path)
        except Exception as exc:
            raise ParserError("Unable to open DOCX document.") from exc

        text_blocks: list[ParsedTextBlock] = []
        paragraphs: list[ParsedTextBlock] = []
        headings: list[ParsedTextBlock] = []

        for paragraph in docx_document.paragraphs:
            text = paragraph.text.strip()
            if not text:
                continue
            style_name = paragraph.style.name.lower() if paragraph.style and paragraph.style.name else ""
            is_heading = "heading" in style_name
            block = ParsedTextBlock(text=text, page_reference=None, is_heading=is_heading)
            text_blocks.append(block)
            if is_heading:
                headings.append(block)
            else:
                paragraphs.append(block)

        return ParsedDocument(
            document_type=DocumentType.DOCX,
            page_count=None,
            page_boundaries=[],
            text_blocks=text_blocks,
            paragraphs=paragraphs,
            headings=headings,
        )
