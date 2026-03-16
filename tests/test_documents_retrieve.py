import uuid
from collections.abc import AsyncGenerator, Generator

import pytest
import pytest_asyncio
from httpx import AsyncClient
from sqlalchemy import select

from app.core.embedding import EXPECTED_EMBEDDING_DIMENSION
from app.core.security import get_current_user_stub
from app.integrations import get_model_router
from app.main import app
from app.models.document import Document
from app.models.document_section import DocumentSection
from app.models.document_section_embedding import DocumentSectionEmbedding
from app.models.user import User
from tests.conftest import TestingSessionLocal

TEST_USER_ID = uuid.UUID("bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb")


def _embedding_vector(index: int) -> list[float]:
    vector = [0.0] * EXPECTED_EMBEDDING_DIMENSION
    vector[index] = 1.0
    return vector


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
            lowered = text.lower()
            if "method" in lowered:
                return _embedding_vector(0)
            if "result" in lowered:
                return _embedding_vector(1)
            return _embedding_vector(2)

    app.dependency_overrides[get_model_router] = lambda: _StubModelRouter()
    yield
    app.dependency_overrides.pop(get_model_router, None)


@pytest_asyncio.fixture(autouse=True)
async def seed_user(db_tables: None) -> AsyncGenerator[None, None]:
    async with TestingSessionLocal() as session:
        session.add(
            User(
                id=TEST_USER_ID,
                email="retrieve-tests@example.com",
                hashed_password="hashed",
                full_name="Retrieve Test User",
                is_active=True,
                is_superuser=False,
            )
        )
        await session.commit()
    yield


async def _seed_embedded_sections() -> tuple[uuid.UUID, uuid.UUID]:
    async with TestingSessionLocal() as session:
        doc_a = Document(
            user_id=TEST_USER_ID,
            filename="doc-a.pdf",
            file_type="pdf",
            file_size=1024,
            page_count=2,
            status="embedded",
            storage_path="/tmp/doc-a.pdf",
        )
        doc_b = Document(
            user_id=TEST_USER_ID,
            filename="doc-b.pdf",
            file_type="pdf",
            file_size=1024,
            page_count=2,
            status="embedded",
            storage_path="/tmp/doc-b.pdf",
        )
        session.add_all([doc_a, doc_b])
        await session.flush()

        sec_a_1 = DocumentSection(
            document_id=doc_a.id,
            section_type="Methodology",
            section_order=1,
            page_reference=1,
            raw_text="Method section text from document A.",
        )
        sec_a_2 = DocumentSection(
            document_id=doc_a.id,
            section_type="Results",
            section_order=2,
            page_reference=2,
            raw_text="Results section text from document A.",
        )
        sec_b_1 = DocumentSection(
            document_id=doc_b.id,
            section_type="Introduction",
            section_order=1,
            page_reference=1,
            raw_text="Introduction text from document B.",
        )
        session.add_all([sec_a_1, sec_a_2, sec_b_1])
        await session.flush()

        session.add_all(
            [
                DocumentSectionEmbedding(
                    section_id=sec_a_1.id,
                    document_id=doc_a.id,
                    embedding=_embedding_vector(0),
                    section_type=sec_a_1.section_type,
                    section_order=sec_a_1.section_order,
                ),
                DocumentSectionEmbedding(
                    section_id=sec_a_2.id,
                    document_id=doc_a.id,
                    embedding=_embedding_vector(1),
                    section_type=sec_a_2.section_type,
                    section_order=sec_a_2.section_order,
                ),
                DocumentSectionEmbedding(
                    section_id=sec_b_1.id,
                    document_id=doc_b.id,
                    embedding=_embedding_vector(2),
                    section_type=sec_b_1.section_type,
                    section_order=sec_b_1.section_order,
                ),
            ]
        )
        await session.commit()
        return doc_a.id, doc_b.id


@pytest.mark.asyncio
async def test_retrieve_returns_semantic_matches(client: AsyncClient) -> None:
    await _seed_embedded_sections()

    response = await client.post(
        "/documents/retrieve",
        json={"query": "method details", "top_k": 2},
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["success"] is True
    assert len(payload["data"]["matches"]) == 2
    assert payload["data"]["matches"][0]["section_type"] == "Methodology"


@pytest.mark.asyncio
async def test_retrieve_supports_document_and_section_filters(client: AsyncClient) -> None:
    doc_a_id, _ = await _seed_embedded_sections()

    response = await client.post(
        "/documents/retrieve",
        json={
            "query": "results trend",
            "top_k": 5,
            "document_id": str(doc_a_id),
            "section_type": "Results",
        },
    )
    assert response.status_code == 200
    payload = response.json()
    matches = payload["data"]["matches"]
    assert len(matches) == 1
    assert matches[0]["section_type"] == "Results"

    async with TestingSessionLocal() as session:
        doc = await session.scalar(select(Document).where(Document.id == doc_a_id))
        assert doc is not None
        assert matches[0]["document_source"] == doc.filename
