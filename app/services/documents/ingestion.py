import re
import uuid
from pathlib import Path

import structlog
from fastapi import UploadFile
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings
from app.core.exceptions import AppError, InternalError, ValidationError
from app.integrations.model_router import ModelRouter
from app.models.document import Document
from app.models.document_section import DocumentSection
from app.services.documents.embedding import DocumentEmbeddingService
from app.services.documents.parsers.base import ParserError
from app.services.documents.parsers.factory import DocumentParserFactory
from app.services.documents.semantic_structurer import SemanticStructurerService
from app.services.documents.types import DocumentType, IngestionResult, SemanticSectionData

logger = structlog.get_logger()

_CHUNK_SIZE_BYTES = 1024 * 1024
_SAFE_FILENAME_PATTERN = re.compile(r"[^A-Za-z0-9._-]+")
_SUPPORTED_EXTENSIONS: dict[str, DocumentType] = {
    ".pdf": DocumentType.PDF,
    ".docx": DocumentType.DOCX,
    ".csv": DocumentType.CSV,
    ".xls": DocumentType.EXCEL,
    ".xlsx": DocumentType.EXCEL,
}
_ALLOWED_MIME_BY_EXTENSION: dict[str, set[str]] = {
    ".pdf": {"application/pdf"},
    ".docx": {"application/vnd.openxmlformats-officedocument.wordprocessingml.document"},
    ".csv": {"text/csv", "application/csv", "text/plain"},
    ".xls": {"application/vnd.ms-excel"},
    ".xlsx": {"application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"},
}
_OLE_MAGIC = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"


class DocumentIngestionService:
    """Secure upload + parsing orchestrator for ingestion stage."""

    def __init__(self, settings: Settings, model_router: ModelRouter) -> None:
        self.settings = settings
        self.parser_factory = DocumentParserFactory()
        self.semantic_structurer = SemanticStructurerService()
        self.embedding_service = DocumentEmbeddingService(model_router=model_router)

    async def ingest(self, db: AsyncSession, user_id: uuid.UUID, upload_file: UploadFile) -> IngestionResult:
        safe_filename, extension = self._validate_upload_metadata(upload_file)

        upload_root = self._ensure_upload_root()
        stored_path = self._build_storage_path(upload_root, extension)
        file_size = 0
        persisted_document: Document | None = None
        persisted_sections: list[DocumentSection] = []
        parse_summary: IngestionResult | None = None

        try:
            file_size = await self._persist_stream(upload_file, stored_path, self.settings.DOCUMENT_MAX_FILE_SIZE_BYTES)
            self._validate_signature(stored_path, extension)

            document_type = _SUPPORTED_EXTENSIONS[extension]
            parser = self.parser_factory.get_parser(document_type)
            parsed_document = parser.parse(stored_path)
            semantic_sections = self._normalize_sections(
                self.semantic_structurer.structure(parsed_document.text_blocks)
            )
            if not semantic_sections:
                raise ValidationError("Could not derive semantic sections from uploaded content.")

            document_record = Document(
                user_id=user_id,
                filename=safe_filename,
                file_type=document_type.value,
                file_size=file_size,
                page_count=parsed_document.page_count,
                status="parsed",
                storage_path=str(stored_path),
            )
            db.add(document_record)
            await db.flush()
            persisted_document = document_record

            for section in semantic_sections:
                section_record = DocumentSection(
                    document_id=document_record.id,
                    section_type=section.section_type,
                    section_order=section.section_order,
                    page_reference=section.page_reference,
                    raw_text=section.raw_text,
                )
                db.add(section_record)
                persisted_sections.append(section_record)

            await db.commit()
            parse_summary = IngestionResult(
                document_id=document_record.id,
                detected_file_type=document_type.value,
                page_count=parsed_document.page_count,
                heading_count=len(parsed_document.headings),
                paragraph_count=len(parsed_document.paragraphs),
                text_block_count=len(parsed_document.text_blocks),
                section_count=len(semantic_sections),
            )
        except ParserError as exc:
            await db.rollback()
            self._safe_unlink(stored_path)
            raise ValidationError("Document parser failed to process this file.", details={"reason": str(exc)}) from exc
        except AppError:
            await db.rollback()
            self._cleanup_staged_file(persisted_document, stored_path)
            raise
        except Exception as exc:
            await db.rollback()
            self._cleanup_staged_file(persisted_document, stored_path)
            logger.exception("document_ingestion_failed", filename=safe_filename, error=str(exc))
            raise InternalError("Document ingestion failed unexpectedly.") from exc
        finally:
            await upload_file.close()

        if persisted_document is None or parse_summary is None:
            raise InternalError("Document ingestion failed before persistence completed.")

        await self.embedding_service.embed_sections(
            db=db,
            document=persisted_document,
            sections=persisted_sections,
        )

        return parse_summary

    def _validate_upload_metadata(self, upload_file: UploadFile) -> tuple[str, str]:
        original_name = upload_file.filename or ""
        safe_filename = self._sanitize_filename(original_name)
        extension = Path(safe_filename).suffix.lower()
        if extension not in _SUPPORTED_EXTENSIONS:
            raise ValidationError(
                message="Unsupported file type.",
                details={"supported_extensions": sorted(_SUPPORTED_EXTENSIONS.keys())},
            )

        content_type = self._normalize_mime(upload_file.content_type)
        allowed_mimes = _ALLOWED_MIME_BY_EXTENSION.get(extension, set())
        if content_type not in allowed_mimes:
            raise ValidationError(
                message="Invalid MIME type for file extension.",
                details={"extension": extension, "content_type": content_type},
            )
        return safe_filename, extension

    async def _persist_stream(self, upload_file: UploadFile, destination: Path, max_size_bytes: int) -> int:
        total_size = 0
        with destination.open("xb") as buffer:
            while True:
                chunk = await upload_file.read(_CHUNK_SIZE_BYTES)
                if not chunk:
                    break
                total_size += len(chunk)
                if total_size > max_size_bytes:
                    raise ValidationError(
                        "File exceeds configured maximum size.",
                        details={"max_size_bytes": max_size_bytes},
                    )
                buffer.write(chunk)

        if total_size == 0:
            raise ValidationError("Uploaded file is empty.")
        return total_size

    def _sanitize_filename(self, filename: str) -> str:
        basename = Path(filename).name.strip()
        if not basename:
            raise ValidationError("Filename is required.")
        safe = _SAFE_FILENAME_PATTERN.sub("_", basename)
        safe = safe.strip("._")
        if not safe:
            safe = "document"
        return safe[:255]

    def _normalize_mime(self, content_type: str | None) -> str:
        if not content_type:
            return ""
        return content_type.split(";")[0].strip().lower()

    def _ensure_upload_root(self) -> Path:
        root = Path(self.settings.DOCUMENT_UPLOAD_DIR).expanduser().resolve()
        root.mkdir(parents=True, exist_ok=True)
        return root

    def _build_storage_path(self, upload_root: Path, extension: str) -> Path:
        generated_name = f"{uuid.uuid4().hex}{extension}"
        candidate = (upload_root / generated_name).resolve()
        if upload_root not in candidate.parents:
            raise InternalError("Invalid upload storage target.")
        return candidate

    def _validate_signature(self, file_path: Path, extension: str) -> None:
        with file_path.open("rb") as file:
            header = file.read(16)

        if extension == ".pdf" and not header.startswith(b"%PDF-"):
            raise ValidationError("Malformed PDF signature.")

        if extension in {".docx", ".xlsx"} and not header.startswith(b"PK"):
            raise ValidationError("Malformed Office Open XML signature.")

        if extension == ".xls" and not header.startswith(_OLE_MAGIC):
            raise ValidationError("Malformed legacy Excel signature.")

        if extension == ".csv":
            with file_path.open("rb") as file:
                sample = file.read(4096)
            if b"\x00" in sample:
                raise ValidationError("Malformed CSV payload.")

    def _safe_unlink(self, file_path: Path) -> None:
        try:
            if file_path.exists():
                file_path.unlink()
        except Exception as exc:
            logger.warning("document_cleanup_failed", path=str(file_path), error=str(exc))

    def _cleanup_staged_file(self, persisted_document: Document | None, file_path: Path) -> None:
        if persisted_document is None:
            self._safe_unlink(file_path)

    def _normalize_sections(self, sections: list[SemanticSectionData]) -> list[SemanticSectionData]:
        """
        Enforces a uniform parser-to-section contract across all file types.
        """
        normalized_sections: list[SemanticSectionData] = []
        for order, section in enumerate(sections, start=1):
            raw_text = section.raw_text.strip()
            if not raw_text:
                continue
            page_reference = section.page_reference if isinstance(section.page_reference, int) and section.page_reference > 0 else None
            normalized_sections.append(
                SemanticSectionData(
                    section_type=section.section_type,
                    section_order=order,
                    page_reference=page_reference,
                    raw_text=raw_text,
                )
            )
        return normalized_sections
