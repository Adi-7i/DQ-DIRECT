import io
import uuid
from collections.abc import AsyncGenerator, Callable, Generator
from pathlib import Path

import pytest
import pytest_asyncio
from httpx import AsyncClient
from sqlalchemy import func, select

from app.core.config import get_settings
from app.core.embedding import EXPECTED_EMBEDDING_DIMENSION
from app.core.security import get_current_user_stub
from app.integrations import get_model_router
from app.main import app
from app.models.document import Document
from app.models.document_section import DocumentSection
from app.models.document_section_embedding import DocumentSectionEmbedding
from app.models.user import User
from tests.conftest import TestingSessionLocal

TEST_USER_ID = uuid.UUID("aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa")


def _test_embedding_vector() -> list[float]:
    return [0.1] * EXPECTED_EMBEDDING_DIMENSION


@pytest.fixture(autouse=True)
def override_auth_dependency() -> Generator[None, None, None]:
    async def _auth_stub() -> str:
        return str(TEST_USER_ID)

    app.dependency_overrides[get_current_user_stub] = _auth_stub
    yield
    app.dependency_overrides.pop(get_current_user_stub, None)


@pytest.fixture(autouse=True)
def override_model_router_dependency() -> Generator[None, None, None]:
    class _StubModelRouter:
        async def embed(self, text: str, role: str = "embedding") -> list[float]:
            return _test_embedding_vector()

    app.dependency_overrides[get_model_router] = lambda: _StubModelRouter()
    yield
    app.dependency_overrides.pop(get_model_router, None)


@pytest_asyncio.fixture(autouse=True)
async def seed_user(db_tables: None) -> AsyncGenerator[None, None]:
    async with TestingSessionLocal() as session:
        user = User(
            id=TEST_USER_ID,
            email="document-tests@example.com",
            hashed_password="hashed",
            full_name="Document Test User",
            is_active=True,
            is_superuser=False,
        )
        session.add(user)
        await session.commit()
    yield


@pytest.fixture(autouse=True)
def isolate_document_settings(tmp_path: Path) -> Generator[None, None, None]:
    settings = get_settings()
    original_upload_dir = settings.DOCUMENT_UPLOAD_DIR
    original_max_size = settings.DOCUMENT_MAX_FILE_SIZE_BYTES
    settings.DOCUMENT_UPLOAD_DIR = str(tmp_path / "uploads")
    settings.DOCUMENT_MAX_FILE_SIZE_BYTES = 5 * 1024 * 1024
    yield
    settings.DOCUMENT_UPLOAD_DIR = original_upload_dir
    settings.DOCUMENT_MAX_FILE_SIZE_BYTES = original_max_size


def _build_pdf_bytes() -> bytes:
    pytest.importorskip("fitz")
    canvas_mod = pytest.importorskip("reportlab.pdfgen.canvas")
    buffer = io.BytesIO()
    canvas = canvas_mod.Canvas(buffer)
    canvas.setFont("Helvetica-Bold", 14)
    canvas.drawString(72, 780, "Abstract")
    canvas.setFont("Helvetica", 11)
    canvas.drawString(72, 760, "This is an abstract section for ingestion testing.")
    canvas.setFont("Helvetica-Bold", 14)
    canvas.drawString(72, 730, "Introduction")
    canvas.setFont("Helvetica", 11)
    canvas.drawString(72, 710, "Introduction body content appears in this paragraph.")
    canvas.showPage()
    canvas.setFont("Helvetica-Bold", 14)
    canvas.drawString(72, 780, "Methodology")
    canvas.setFont("Helvetica", 11)
    canvas.drawString(72, 760, "Methodology details go here.")
    canvas.setFont("Helvetica-Bold", 14)
    canvas.drawString(72, 730, "Results")
    canvas.setFont("Helvetica", 11)
    canvas.drawString(72, 710, "Results summary is listed in this block.")
    canvas.setFont("Helvetica-Bold", 14)
    canvas.drawString(72, 680, "Conclusion")
    canvas.setFont("Helvetica", 11)
    canvas.drawString(72, 660, "Concluding remarks for test coverage.")
    canvas.setFont("Helvetica-Bold", 14)
    canvas.drawString(72, 630, "References")
    canvas.setFont("Helvetica", 11)
    canvas.drawString(72, 610, "[1] Doe, J. (2024). Document intelligence.")
    canvas.save()
    return buffer.getvalue()


def _build_docx_bytes() -> bytes:
    docx_mod = pytest.importorskip("docx")
    doc = docx_mod.Document()
    doc.add_heading("Abstract", level=1)
    doc.add_paragraph("This DOCX file validates parser modularity.")
    doc.add_heading("Introduction", level=1)
    doc.add_paragraph("Introduction section text for semantic structuring.")
    doc.add_heading("Methodology", level=1)
    doc.add_paragraph("Methodology section text.")
    doc.add_heading("Results", level=1)
    doc.add_paragraph("Results section text.")
    doc.add_heading("Conclusion", level=1)
    doc.add_paragraph("Conclusion section text.")
    doc.add_heading("References", level=1)
    doc.add_paragraph("[1] Example reference.")
    output = io.BytesIO()
    doc.save(output)
    return output.getvalue()


def _build_csv_bytes() -> bytes:
    return b"title,score\nalpha,95\nbeta,88\n"


def _build_xlsx_bytes() -> bytes:
    pd = pytest.importorskip("pandas")
    buffer = io.BytesIO()
    dataframe = pd.DataFrame(
        {
            "section": ["Abstract", "Introduction", "Results", "Conclusion", "References"],
            "text": [
                "Spreadsheet abstract.",
                "Spreadsheet introduction body.",
                "Spreadsheet results body.",
                "Spreadsheet conclusion body.",
                "[1] Spreadsheet reference.",
            ],
        }
    )
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        dataframe.to_excel(writer, sheet_name="Research", index=False)
    return buffer.getvalue()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("filename", "mime", "builder", "expected_type"),
    [
        ("paper.pdf", "application/pdf", _build_pdf_bytes, "pdf"),
        ("paper.docx", "application/vnd.openxmlformats-officedocument.wordprocessingml.document", _build_docx_bytes, "docx"),
        ("paper.csv", "text/csv", _build_csv_bytes, "csv"),
        ("paper.xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", _build_xlsx_bytes, "excel"),
    ],
)
async def test_upload_supported_document_types(
    client: AsyncClient,
    filename: str,
    mime: str,
    builder: Callable[[], bytes],
    expected_type: str,
) -> None:
    payload = builder()
    response = await client.post(
        "/documents/upload",
        files={"file": (filename, payload, mime)},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["success"] is True
    assert body["data"]["detected_file_type"] == expected_type
    assert body["data"]["section_count"] >= 1
    assert body["data"]["parse_summary"]["text_block_count"] >= 1

    document_id = uuid.UUID(body["data"]["document_id"])
    async with TestingSessionLocal() as session:
        document = await session.scalar(select(Document).where(Document.id == document_id))
        assert document is not None
        assert document.status == "embedded"

        result = await session.execute(
            select(DocumentSection)
            .where(DocumentSection.document_id == document_id)
            .order_by(DocumentSection.section_order)
        )
        sections = result.scalars().all()
        embedding_result = await session.execute(
            select(DocumentSectionEmbedding).where(DocumentSectionEmbedding.document_id == document_id)
        )
        embeddings = embedding_result.scalars().all()

    assert len(sections) == body["data"]["section_count"]
    assert len(embeddings) == len(sections)
    assert [section.section_order for section in sections] == list(range(1, len(sections) + 1))
    assert all(section.section_type for section in sections)
    assert all(section.raw_text.strip() for section in sections)

    if expected_type == "pdf":
        assert any(section.page_reference is not None for section in sections)
    else:
        assert all(section.page_reference is None for section in sections)


@pytest.mark.asyncio
async def test_upload_rejects_unsupported_extension(client: AsyncClient) -> None:
    response = await client.post(
        "/documents/upload",
        files={"file": ("unsafe.exe", b"malicious", "application/octet-stream")},
    )
    assert response.status_code == 422
    body = response.json()
    assert body["success"] is False
    assert body["error"]["code"] == "VALIDATION_ERROR"


@pytest.mark.asyncio
async def test_upload_rejects_invalid_mime(client: AsyncClient) -> None:
    response = await client.post(
        "/documents/upload",
        files={"file": ("paper.csv", b"title,score\nA,1\n", "application/pdf")},
    )
    assert response.status_code == 422
    body = response.json()
    assert body["success"] is False
    assert body["error"]["code"] == "VALIDATION_ERROR"


@pytest.mark.asyncio
async def test_upload_rejects_oversized_file(client: AsyncClient) -> None:
    settings = get_settings()
    original_limit = settings.DOCUMENT_MAX_FILE_SIZE_BYTES
    settings.DOCUMENT_MAX_FILE_SIZE_BYTES = 16
    try:
        response = await client.post(
            "/documents/upload",
            files={"file": ("paper.csv", b"title,score\nalpha,95\nbeta,88\n", "text/csv")},
        )
    finally:
        settings.DOCUMENT_MAX_FILE_SIZE_BYTES = original_limit

    assert response.status_code == 422
    body = response.json()
    assert body["success"] is False
    assert body["error"]["code"] == "VALIDATION_ERROR"


@pytest.mark.asyncio
async def test_upload_rejects_malformed_pdf_and_cleans_artifacts(client: AsyncClient) -> None:
    settings = get_settings()
    upload_root = Path(settings.DOCUMENT_UPLOAD_DIR)

    response = await client.post(
        "/documents/upload",
        files={"file": ("broken.pdf", b"not-a-real-pdf", "application/pdf")},
    )
    assert response.status_code == 422

    async with TestingSessionLocal() as session:
        count = await session.scalar(select(func.count()).select_from(Document))
        assert count == 0

    files = list(upload_root.glob("*")) if upload_root.exists() else []
    assert files == []
