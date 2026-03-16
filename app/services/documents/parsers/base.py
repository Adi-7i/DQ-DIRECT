from abc import ABC, abstractmethod
from pathlib import Path

from app.services.documents.types import ParsedDocument


class ParserError(Exception):
    """Raised when an uploaded document cannot be parsed safely."""


class BaseDocumentParser(ABC):
    """Contract for file-type-specific parser implementations."""

    @abstractmethod
    def parse(self, file_path: Path) -> ParsedDocument:
        """Parses a file from disk into a normalized parsed document representation."""
