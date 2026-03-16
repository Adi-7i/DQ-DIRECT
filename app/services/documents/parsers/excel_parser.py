from pathlib import Path

from app.services.documents.parsers.base import BaseDocumentParser, ParserError
from app.services.documents.types import DocumentType, ParsedDocument, ParsedTextBlock


class ExcelDocumentParser(BaseDocumentParser):
    """Parses Excel files into sheet-aware text blocks."""

    def parse(self, file_path: Path) -> ParsedDocument:
        try:
            import pandas as pd
        except ImportError as exc:
            raise RuntimeError("pandas is required for Excel ingestion.") from exc

        try:
            workbook = pd.read_excel(file_path, sheet_name=None, dtype=str)
        except Exception as exc:
            raise ParserError("Unable to parse Excel document.") from exc

        text_blocks: list[ParsedTextBlock] = []
        paragraphs: list[ParsedTextBlock] = []
        headings: list[ParsedTextBlock] = []

        for sheet_name, dataframe in workbook.items():
            sheet_heading = ParsedTextBlock(
                text=f"Sheet: {sheet_name}",
                page_reference=None,
                is_heading=True,
            )
            text_blocks.append(sheet_heading)
            headings.append(sheet_heading)

            normalized = dataframe.fillna("")
            for _, row in normalized.iterrows():
                cells: list[str] = []
                for column in normalized.columns:
                    value = str(row[column]).strip()
                    if value:
                        cells.append(f"{column}: {value}")
                if not cells:
                    continue
                row_text = " | ".join(cells)
                row_block = ParsedTextBlock(text=row_text, page_reference=None, is_heading=False)
                text_blocks.append(row_block)
                paragraphs.append(row_block)

        return ParsedDocument(
            document_type=DocumentType.EXCEL,
            page_count=None,
            page_boundaries=[],
            text_blocks=text_blocks,
            paragraphs=paragraphs,
            headings=headings,
        )
