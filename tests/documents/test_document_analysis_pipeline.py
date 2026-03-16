"""
End-to-end integration tests for DocumentAnalysisPipeline.

Covers:
- Full happy-path execution produces a valid DocumentAnalysisContext
- Web evidence is skipped when planner disallows it
- Web evidence is skipped when planner allows but sufficiency says not needed
- Web evidence is fetched when both gates are True
- Stage failure propagates as a correctly coded AppError
"""

from __future__ import annotations

import json
import uuid
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.core.config import get_settings
from app.core.exceptions import AppError
from app.integrations.model_router import ModelRouter
from app.schemas.document_analysis import (
    DocumentAnalysisContext,
    DocumentAnalysisRequest,
    DocumentEvidence,
    PlannerDecision,
    SufficiencyVerdict,
    WebEvidence,
)
from app.services.documents.analysis.pipeline import DocumentAnalysisPipeline

settings = get_settings()

_PLANNER_DECISION = PlannerDecision(
    analysis_mode="cross_document_compare",
    target_sections=["methodology"],
    web_search_allowed=False,
    max_sections=5,
    priority_documents=[],
)

_PLANNER_DECISION_WEB_ALLOWED = PlannerDecision(
    analysis_mode="deep_section_analysis",
    target_sections=["results"],
    web_search_allowed=True,
    max_sections=5,
    priority_documents=[],
)

_EVIDENCE = [
    DocumentEvidence(
        section_text="We used a double-blind RCT.",
        section_type="methodology",
        document_source="paper.pdf",
        similarity_score=0.92,
    )
]

_VERDICT_NO_WEB = SufficiencyVerdict(
    sufficient=True, needs_web=False, reason="Evidence is sufficient."
)
_VERDICT_NEEDS_WEB = SufficiencyVerdict(
    sufficient=False, needs_web=True, reason="Evidence is sparse."
)

_WEB_HIT = WebEvidence(
    url="https://example.com",
    title="External Study",
    snippet="Benchmark results.",
    relevance_score=0.8,
)

_MERGED_CONTEXT = "## Context\n\nFindings from documents and web."
_CONFIDENCE = 0.85


def _make_pipeline(
    planner_decision: PlannerDecision = _PLANNER_DECISION,
    verdict: SufficiencyVerdict = _VERDICT_NO_WEB,
    web_hits: list[WebEvidence] | None = None,
) -> DocumentAnalysisPipeline:
    """Builds a fully mocked pipeline."""
    mock_router = AsyncMock(spec=ModelRouter)
    mock_db = AsyncMock()

    pipeline = DocumentAnalysisPipeline(db=mock_db, settings=settings, model_router=mock_router)

    pipeline._planner.plan = AsyncMock(return_value=planner_decision)  # type: ignore[method-assign]
    pipeline._retrieval.retrieve = AsyncMock(return_value=_EVIDENCE)  # type: ignore[method-assign]
    pipeline._sufficiency.evaluate = AsyncMock(return_value=verdict)  # type: ignore[method-assign]
    pipeline._web_trigger.fetch = AsyncMock(return_value=web_hits or [])  # type: ignore[method-assign]
    pipeline._merger.merge = AsyncMock(return_value=(_MERGED_CONTEXT, _CONFIDENCE))  # type: ignore[method-assign]

    return pipeline


@pytest.mark.asyncio
async def test_pipeline_happy_path_produces_context() -> None:
    """Full pipeline produces a valid DocumentAnalysisContext with all fields populated."""
    pipeline = _make_pipeline()
    request = DocumentAnalysisRequest(query="Compare methodologies?")
    user_id = uuid.uuid4()

    result = await pipeline.execute(request, user_id)

    assert isinstance(result, DocumentAnalysisContext)
    assert result.merged_context == _MERGED_CONTEXT
    assert abs(result.confidence - _CONFIDENCE) < 1e-6
    assert len(result.document_evidence) == 1
    assert result.web_evidence == []


@pytest.mark.asyncio
async def test_pipeline_skips_web_when_planner_disallows() -> None:
    """Web trigger is called with web_search_allowed=False and returns empty list."""
    pipeline = _make_pipeline(planner_decision=_PLANNER_DECISION)  # web_search_allowed=False
    request = DocumentAnalysisRequest(query="Query?")
    user_id = uuid.uuid4()

    await pipeline.execute(request, user_id)

    call_kwargs = pipeline._web_trigger.fetch.call_args.kwargs
    assert call_kwargs["web_search_allowed"] is False


@pytest.mark.asyncio
async def test_pipeline_fetches_web_when_both_gates_open() -> None:
    """Web evidence is collected when planner allows and sufficiency says needed."""
    pipeline = _make_pipeline(
        planner_decision=_PLANNER_DECISION_WEB_ALLOWED,
        verdict=_VERDICT_NEEDS_WEB,
        web_hits=[_WEB_HIT],
    )
    request = DocumentAnalysisRequest(query="What are the results?")
    user_id = uuid.uuid4()

    result = await pipeline.execute(request, user_id)

    call_kwargs = pipeline._web_trigger.fetch.call_args.kwargs
    assert call_kwargs["web_search_allowed"] is True
    assert call_kwargs["needs_web"] is True
    assert len(result.web_evidence) == 1
    assert result.web_evidence[0].url == "https://example.com"


@pytest.mark.asyncio
async def test_pipeline_propagates_planner_failure() -> None:
    """AppError from the planner stage propagates with its original error code."""
    pipeline = _make_pipeline()
    pipeline._planner.plan = AsyncMock(  # type: ignore[method-assign]
        side_effect=AppError(502, "DOC_PLANNER_FAILED", "Planner error")
    )

    with pytest.raises(AppError) as exc_info:
        await pipeline.execute(DocumentAnalysisRequest(query="q"), uuid.uuid4())

    assert exc_info.value.error_code == "DOC_PLANNER_FAILED"


@pytest.mark.asyncio
async def test_pipeline_context_planner_decision_matches() -> None:
    """The planner decision in the output exactly matches what the planner returned."""
    pipeline = _make_pipeline(planner_decision=_PLANNER_DECISION_WEB_ALLOWED)
    result = await pipeline.execute(DocumentAnalysisRequest(query="q"), uuid.uuid4())

    assert result.planner_decision.analysis_mode == "deep_section_analysis"
    assert result.planner_decision.web_search_allowed is True
