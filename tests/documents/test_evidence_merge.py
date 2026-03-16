"""
Unit tests for EvidenceMergeService.

Covers:
- Valid model response produces a non-empty merged context and confidence in [0.0, 1.0]
- Empty evidence lists bypass the model call with a safe fallback
- Confidence value is clamped to [0.0, 1.0] even if model returns out-of-range float
- Malformed JSON raises AppError EVIDENCE_MERGE_PARSE_ERROR
- Model failure raises AppError EVIDENCE_MERGE_FAILED
"""

from __future__ import annotations

import json
from unittest.mock import AsyncMock

import pytest

from app.core.config import get_settings
from app.core.exceptions import AppError
from app.integrations.model_router import ModelResponse, ModelRouter
from app.schemas.document_analysis import DocumentEvidence, WebEvidence
from app.services.documents.analysis.evidence_merge import EvidenceMergeService

settings = get_settings()

_VALID_MERGE = {
    "merged_context": "## Evidence Summary\n\nThe documents discuss RCT methodology...",
    "confidence": 0.87,
}


def _mock_response(content: str) -> ModelResponse:
    return ModelResponse(content=content, usage={}, raw_response={})


def _make_doc_evidence() -> list[DocumentEvidence]:
    return [
        DocumentEvidence(
            section_text="Results show 95% accuracy.",
            section_type="results",
            document_source="study.pdf",
            similarity_score=0.9,
        )
    ]


def _make_web_evidence() -> list[WebEvidence]:
    return [
        WebEvidence(
            url="https://example.com/paper",
            title="Related Study",
            snippet="Accuracy benchmark: 94.5%",
            relevance_score=0.78,
        )
    ]


@pytest.mark.asyncio
async def test_merge_returns_context_and_confidence() -> None:
    """Valid model output produces a non-empty string and confidence in range."""
    mock_router = AsyncMock(spec=ModelRouter)
    mock_router.generate = AsyncMock(return_value=_mock_response(json.dumps(_VALID_MERGE)))

    service = EvidenceMergeService(settings, mock_router)
    context, confidence = await service.merge("query", _make_doc_evidence(), _make_web_evidence())

    assert len(context) > 0
    assert 0.0 <= confidence <= 1.0


@pytest.mark.asyncio
async def test_merge_bypasses_model_on_empty_evidence() -> None:
    """Both lists empty returns a zero-confidence fallback without a model call."""
    mock_router = AsyncMock(spec=ModelRouter)

    service = EvidenceMergeService(settings, mock_router)
    context, confidence = await service.merge("query", [], [])

    mock_router.generate.assert_not_called()
    assert confidence == 0.0
    assert len(context) > 0  # Should return informative fallback string


@pytest.mark.asyncio
async def test_merge_clamps_confidence_to_range() -> None:
    """Confidence is clamped to [0.0, 1.0] even when model returns 1.5."""
    out_of_range = {**_VALID_MERGE, "confidence": 1.5}
    mock_router = AsyncMock(spec=ModelRouter)
    mock_router.generate = AsyncMock(return_value=_mock_response(json.dumps(out_of_range)))

    service = EvidenceMergeService(settings, mock_router)
    _, confidence = await service.merge("query", _make_doc_evidence(), [])

    assert confidence <= 1.0


@pytest.mark.asyncio
async def test_merge_raises_on_malformed_json() -> None:
    """Unparseable model response raises AppError EVIDENCE_MERGE_PARSE_ERROR."""
    mock_router = AsyncMock(spec=ModelRouter)
    mock_router.generate = AsyncMock(return_value=_mock_response("not json"))

    service = EvidenceMergeService(settings, mock_router)

    with pytest.raises(AppError) as exc_info:
        await service.merge("query", _make_doc_evidence(), [])

    assert exc_info.value.error_code == "EVIDENCE_MERGE_PARSE_ERROR"


@pytest.mark.asyncio
async def test_merge_raises_on_model_failure() -> None:
    """Model exception propagates as AppError EVIDENCE_MERGE_FAILED."""
    mock_router = AsyncMock(spec=ModelRouter)
    mock_router.generate = AsyncMock(side_effect=RuntimeError("provider down"))

    service = EvidenceMergeService(settings, mock_router)

    with pytest.raises(AppError) as exc_info:
        await service.merge("query", _make_doc_evidence(), [])

    assert exc_info.value.error_code == "EVIDENCE_MERGE_FAILED"
