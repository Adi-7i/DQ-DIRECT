from collections.abc import Generator
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.core.config import get_settings
from app.schemas.research import SearchResult
from app.services.research.searchxng import SearchXNGService


@pytest.fixture
def mock_httpx_get() -> Generator[AsyncMock, None, None]:
    with patch("httpx.AsyncClient.get", new_callable=AsyncMock) as mock_get:
        yield mock_get

async def test_searchxng_success(mock_httpx_get: AsyncMock) -> None:
    """Verify SearchXNGService iterates and normalizes API objects to Pydantic SearchResults."""
    settings = get_settings()
    service = SearchXNGService(settings)

    mock_response = MagicMock()
    mock_response.raise_for_status = lambda: None
    mock_response.json.return_value = {
        "results": [
            {"url": "https://example.com/1", "title": "Example 1", "content": "Snippet 1", "engine": "google"},
            {"url": "https://example.com/2", "title": "Example 2", "content": "Snippet 2", "engine": "bing"}
        ]
    }
    mock_httpx_get.return_value = mock_response

    results = await service.search(["query 1"])

    assert len(results) == 2
    assert isinstance(results[0], SearchResult)
    assert results[0].url == "https://example.com/1"
    assert results[0].title == "Example 1"
    assert results[1].source == "bing"

async def test_searchxng_deduplication(mock_httpx_get: AsyncMock) -> None:
    """Verify that redundant URLs from identical subqueries are stripped in pipeline."""
    settings = get_settings()
    service = SearchXNGService(settings)

    mock_response = MagicMock()
    mock_response.raise_for_status = lambda: None
    mock_response.json.return_value = {
        "results": [
            {"url": "https://example.com/duplicate", "title": "Duplicate", "content": "Snippet", "engine": "google"},
            {"url": "https://example.com/duplicate", "title": "Duplicate 2", "content": "Snippet 2", "engine": "bing"}
        ]
    }
    mock_httpx_get.return_value = mock_response

    results = await service.search(["query 1", "query 2"])

    assert len(results) == 1
    assert results[0].url == "https://example.com/duplicate"
