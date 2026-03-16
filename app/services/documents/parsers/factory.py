from app.services.documents.parsers.base import BaseDocumentParser
from app.services.documents.parsers.csv_parser import CSVDocumentParser
from app.services.documents.parsers.docx_parser import DOCXDocumentParser
from app.services.documents.parsers.excel_parser import ExcelDocumentParser
from app.services.documents.parsers.pdf_parser import PDFDocumentParser
from app.services.documents.types import DocumentType


class DocumentParserFactory:
    """Resolves parser implementations for supported document file types."""

    def __init__(self) -> None:
        self._registry: dict[DocumentType, BaseDocumentParser] = {
            DocumentType.PDF: PDFDocumentParser(),
            DocumentType.DOCX: DOCXDocumentParser(),
            DocumentType.CSV: CSVDocumentParser(),
            DocumentType.EXCEL: ExcelDocumentParser(),
        }

    def get_parser(self, document_type: DocumentType) -> BaseDocumentParser:
        parser = self._registry.get(document_type)
        if parser is None:
            raise ValueError(f"Unsupported parser type: {document_type}")
        return parser
