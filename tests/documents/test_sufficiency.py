"""
Unit tests for EvidenceSufficiencyService.

Covers:
- Valid model response is parsed into a SufficiencyVerdict
- Empty evidence list short-circuits without a model call
- Malformed JSON raises AppError with SUFFICIENCY_PARSE_ERROR code
- Model failure raises AppError with SUFFICIENCY_EVAL_FAILED code
"""

from __future__ import annotations

import json
from unittest.mock import AsyncMock

import pytest

from app.core.config import get_settings
from app.core.exceptions import AppError
from app.integrations.model_router import ModelResponse, ModelRouter
from app.schemas.document_analysis import DocumentEvidence
from app.services.documents.analysis.sufficiency import EvidenceSufficiencyService

settings = get_settings()

_VERDICT_SUFFICIENT = {"sufficient": True, "needs_web": False, "reason": "All sections covered."}
_VERDICT_INSUFFICIENT = {"sufficient": False, "needs_web": True, "reason": "Evidence too sparse."}


def _make_evidence() -> list[DocumentEvidence]:
    return [
        DocumentEvidence(
            section_text="Methodology: we used a double-blind RCT.",
            section_type="methodology",
            document_source="paper.pdf",
            similarity_score=0.92,
        )
    ]


def _mock_response(content: str) -> ModelResponse:
    return ModelResponse(content=content, usage={}, raw_response={})


@pytest.mark.asyncio
async def test_evaluate_returns_sufficient_verdict() -> None:
    """Well-formed model response produces a correct SufficiencyVerdict."""
    mock_router = AsyncMock(spec=ModelRouter)
    mock_router.generate = AsyncMock(return_value=_mock_response(json.dumps(_VERDICT_SUFFICIENT)))

    service = EvidenceSufficiencyService(settings, mock_router)
    verdict = await service.evaluate("What is the methodology?", _make_evidence())

    assert verdict.sufficient is True
    assert verdict.needs_web is False
    assert verdict.reason == "All sections covered."


@pytest.mark.asyncio
async def test_evaluate_short_circuits_on_empty_evidence() -> None:
    """Empty evidence bypasses the model call and returns an insufficient verdict."""
    mock_router = AsyncMock(spec=ModelRouter)

    service = EvidenceSufficiencyService(settings, mock_router)
    verdict = await service.evaluate("Any question", evidence=[])

    mock_router.generate.assert_not_called()
    assert verdict.sufficient is False
    assert verdict.needs_web is True


@pytest.mark.asyncio
async def test_evaluate_raises_on_malformed_json() -> None:
    """Unparseable response raises AppError with SUFFICIENCY_PARSE_ERROR."""
    mock_router = AsyncMock(spec=ModelRouter)
    mock_router.generate = AsyncMock(return_value=_mock_response("{ invalid json"))

    service = EvidenceSufficiencyService(settings, mock_router)

    with pytest.raises(AppError) as exc_info:
        await service.evaluate("query", _make_evidence())

    assert exc_info.value.error_code == "SUFFICIENCY_PARSE_ERROR"


@pytest.mark.asyncio
async def test_evaluate_raises_on_model_failure() -> None:
    """Model exception is wrapped into AppError SUFFICIENCY_EVAL_FAILED."""
    mock_router = AsyncMock(spec=ModelRouter)
    mock_router.generate = AsyncMock(side_effect=ConnectionError("timeout"))

    service = EvidenceSufficiencyService(settings, mock_router)

    with pytest.raises(AppError) as exc_info:
        await service.evaluate("query", _make_evidence())

    assert exc_info.value.error_code == "SUFFICIENCY_EVAL_FAILED"
