from pathlib import Path

from app.services.documents.parsers.base import BaseDocumentParser, ParserError
from app.services.documents.types import DocumentType, ParsedDocument, ParsedTextBlock


class CSVDocumentParser(BaseDocumentParser):
    """Parses CSV files into row-oriented text blocks."""

    def parse(self, file_path: Path) -> ParsedDocument:
        try:
            import pandas as pd
        except ImportError as exc:
            raise RuntimeError("pandas is required for CSV ingestion.") from exc

        try:
            dataframe = pd.read_csv(file_path, dtype=str, keep_default_na=False)
        except Exception as exc:
            raise ParserError("Unable to parse CSV document.") from exc

        text_blocks: list[ParsedTextBlock] = []
        paragraphs: list[ParsedTextBlock] = []
        headings: list[ParsedTextBlock] = []

        columns = [str(column).strip() for column in dataframe.columns]
        header_text = f"Dataset Columns: {', '.join(columns)}" if columns else "Dataset Columns: unavailable"
        header_block = ParsedTextBlock(text=header_text, page_reference=None, is_heading=True)
        text_blocks.append(header_block)
        headings.append(header_block)

        for _, row in dataframe.iterrows():
            cells: list[str] = []
            for column in dataframe.columns:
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
            document_type=DocumentType.CSV,
            page_count=None,
            page_boundaries=[],
            text_blocks=text_blocks,
            paragraphs=paragraphs,
            headings=headings,
        )
