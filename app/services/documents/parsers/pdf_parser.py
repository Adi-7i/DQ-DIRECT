import re
import statistics
from pathlib import Path
from typing import Any

from app.services.documents.parsers.base import BaseDocumentParser, ParserError
from app.services.documents.types import DocumentType, ParsedDocument, ParsedTextBlock


class PDFDocumentParser(BaseDocumentParser):
    """Parses PDF documents using PyMuPDF while preserving page-level references."""

    _SECTION_HEADING_PATTERN = re.compile(
        r"^\s*(\d+(\.\d+)*)?\s*(abstract|introduction|methodology|methods|results|discussion|conclusion|references)\s*$",
        re.IGNORECASE,
    )

    def parse(self, file_path: Path) -> ParsedDocument:
        fitz = self._load_fitz()
        document = self._open_document(fitz, file_path)
        try:
            extracted_blocks, font_sizes, page_count = self._extract_blocks(document)
        finally:
            document.close()
        return self._build_parsed_document(extracted_blocks, font_sizes, page_count)

    def _load_fitz(self) -> Any:
        try:
            import fitz
        except ImportError as exc:
            raise RuntimeError("PyMuPDF is required for PDF ingestion.") from exc
        return fitz

    def _open_document(self, fitz: Any, file_path: Path) -> Any:
        try:
            return fitz.open(file_path)
        except Exception as exc:
            raise ParserError("Unable to open PDF document.") from exc

    def _extract_blocks(self, document: Any) -> tuple[list[tuple[str, int, float, bool]], list[float], int]:
        extracted_blocks: list[tuple[str, int, float, bool]] = []
        font_sizes: list[float] = []
        page_count = document.page_count

        try:
            for page_index in range(document.page_count):
                page = document.load_page(page_index)
                page_dict = page.get_text("dict")
                for block in page_dict.get("blocks", []):
                    parsed = self._extract_text_block(block)
                    if parsed is None:
                        continue
                    block_text, block_max_size, line_is_bold = parsed
                    if block_max_size > 0:
                        font_sizes.append(block_max_size)
                    extracted_blocks.append((block_text, page_index + 1, block_max_size, line_is_bold))
        except Exception as exc:
            raise ParserError("Failed while extracting text from PDF.") from exc

        return extracted_blocks, font_sizes, page_count

    def _extract_text_block(self, block: dict[str, Any]) -> tuple[str, float, bool] | None:
        if block.get("type") != 0:
            return None

        lines = block.get("lines", [])
        line_texts: list[str] = []
        line_sizes: list[float] = []
        line_is_bold = False

        for line in lines:
            spans = line.get("spans", [])
            fragments: list[str] = []
            for span in spans:
                span_text = str(span.get("text", "")).strip()
                if not span_text:
                    continue
                fragments.append(span_text)
                span_size = float(span.get("size", 0))
                if span_size > 0:
                    line_sizes.append(span_size)
                if "bold" in str(span.get("font", "")).lower():
                    line_is_bold = True

            if fragments:
                line_texts.append(" ".join(fragments))

        block_text = "\n".join(line_texts).strip()
        if not block_text:
            return None
        return block_text, (max(line_sizes) if line_sizes else 0.0), line_is_bold

    def _build_parsed_document(
        self,
        extracted_blocks: list[tuple[str, int, float, bool]],
        font_sizes: list[float],
        page_count: int,
    ) -> ParsedDocument:
        text_blocks: list[ParsedTextBlock] = []
        paragraphs: list[ParsedTextBlock] = []
        headings: list[ParsedTextBlock] = []
        median_font = statistics.median(font_sizes) if font_sizes else 11.0

        for block_text, page_reference, font_size, is_bold in extracted_blocks:
            is_heading = self._is_heading(block_text, font_size, median_font, is_bold)
            block = ParsedTextBlock(text=block_text, page_reference=page_reference, is_heading=is_heading)
            text_blocks.append(block)
            if is_heading:
                headings.append(block)
            for paragraph_text in self._split_paragraphs(block_text):
                paragraphs.append(ParsedTextBlock(text=paragraph_text, page_reference=page_reference, is_heading=False))

        return ParsedDocument(
            document_type=DocumentType.PDF,
            page_count=page_count,
            page_boundaries=list(range(1, page_count + 1)),
            text_blocks=text_blocks,
            paragraphs=paragraphs,
            headings=headings,
        )

    def _split_paragraphs(self, block_text: str) -> list[str]:
        parts = [part.strip() for part in re.split(r"\n\s*\n", block_text) if part.strip()]
        if parts:
            return parts
        fallback = block_text.strip()
        return [fallback] if fallback else []

    def _is_heading(self, text: str, font_size: float, median_font: float, is_bold: bool) -> bool:
        normalized = " ".join(text.split()).strip()
        if not normalized:
            return False
        if len(normalized) > 180:
            return False
        if self._SECTION_HEADING_PATTERN.match(normalized):
            return True
        if normalized.endswith(".") and len(normalized.split()) > 12:
            return False
        if font_size >= median_font * 1.15:
            return True
        if is_bold and len(normalized.split()) <= 12:
            return True
        uppercase_ratio = sum(1 for char in normalized if char.isupper()) / max(len(normalized), 1)
        return uppercase_ratio > 0.5 and len(normalized.split()) <= 10
