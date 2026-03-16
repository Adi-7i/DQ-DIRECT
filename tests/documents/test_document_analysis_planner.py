"""
Unit tests for DocumentAnalysisPlannerService.

Covers:
- Valid planner response is parsed into a PlannerDecision
- Markdown-fenced JSON is correctly stripped before parsing
- Malformed model response raises AppError PLANNER_PARSE_ERROR
- Model call failure raises AppError DOC_PLANNER_FAILED
"""

from __future__ import annotations

import json
import uuid
from unittest.mock import AsyncMock

import pytest

from app.core.config import get_settings
from app.core.exceptions import AppError
from app.integrations.model_router import ModelResponse, ModelRouter
from app.schemas.document_analysis import DocumentAnalysisRequest
from app.services.documents.analysis.planner import DocumentAnalysisPlannerService

settings = get_settings()

_VALID_DECISION = {
    "analysis_mode": "cross_document_compare",
    "target_sections": ["methodology", "results"],
    "web_search_allowed": True,
    "max_sections": 10,
    "priority_documents": [],
}


def _make_request(**kwargs) -> DocumentAnalysisRequest:
    return DocumentAnalysisRequest(query="Compare methodologies across uploaded papers", **kwargs)


def _mock_response(content: str) -> ModelResponse:
    return ModelResponse(content=content, usage={}, raw_response={})


@pytest.mark.asyncio
async def test_plan_returns_valid_planner_decision() -> None:
    """Valid JSON response produces a populated PlannerDecision."""
    mock_router = AsyncMock(spec=ModelRouter)
    mock_router.generate = AsyncMock(return_value=_mock_response(json.dumps(_VALID_DECISION)))

    service = DocumentAnalysisPlannerService(settings, mock_router)
    result = await service.plan(_make_request())

    assert result.analysis_mode == "cross_document_compare"
    assert result.target_sections == ["methodology", "results"]
    assert result.web_search_allowed is True
    assert result.max_sections == 10
    assert result.priority_documents == []


@pytest.mark.asyncio
async def test_plan_strips_markdown_fences() -> None:
    """Planner correctly strips ```json …``` wrappers before parsing."""
    fenced = f"```json\n{json.dumps(_VALID_DECISION)}\n```"
    mock_router = AsyncMock(spec=ModelRouter)
    mock_router.generate = AsyncMock(return_value=_mock_response(fenced))

    service = DocumentAnalysisPlannerService(settings, mock_router)
    result = await service.plan(_make_request())

    assert result.analysis_mode == "cross_document_compare"


@pytest.mark.asyncio
async def test_plan_raises_on_malformed_json() -> None:
    """Unparseable model output raises AppError with DOC_PLANNER_PARSE_ERROR code."""
    mock_router = AsyncMock(spec=ModelRouter)
    mock_router.generate = AsyncMock(return_value=_mock_response("not json at all"))

    service = DocumentAnalysisPlannerService(settings, mock_router)

    with pytest.raises(AppError) as exc_info:
        await service.plan(_make_request())

    assert exc_info.value.error_code == "DOC_PLANNER_PARSE_ERROR"


@pytest.mark.asyncio
async def test_plan_raises_on_model_failure() -> None:
    """Model layer exception is wrapped into AppError DOC_PLANNER_FAILED."""
    mock_router = AsyncMock(spec=ModelRouter)
    mock_router.generate = AsyncMock(side_effect=RuntimeError("network timeout"))

    service = DocumentAnalysisPlannerService(settings, mock_router)

    with pytest.raises(AppError) as exc_info:
        await service.plan(_make_request())

    assert exc_info.value.error_code == "DOC_PLANNER_FAILED"


@pytest.mark.asyncio
async def test_plan_includes_document_ids_in_prompt() -> None:
    """Document IDs from the request are passed to the model (via generate call args)."""
    doc_id = uuid.uuid4()
    mock_router = AsyncMock(spec=ModelRouter)
    mock_router.generate = AsyncMock(return_value=_mock_response(json.dumps(_VALID_DECISION)))

    service = DocumentAnalysisPlannerService(settings, mock_router)
    await service.plan(_make_request(document_ids=[doc_id]))

    call_args = mock_router.generate.call_args
    user_message = call_args[0][0].messages[1]["content"]
    assert str(doc_id) in user_message
