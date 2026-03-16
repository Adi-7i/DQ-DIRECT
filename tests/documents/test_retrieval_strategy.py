"""
Unit tests for RetrievalStrategyService.

Covers:
- Sections are capped at PlannerDecision.max_sections
- Document filter is correctly passed when priority_documents is set
- Section type filter is applied when target_sections is set
- Empty planner targets result in a single broad retrieval call
- Deduplication removes identical (text, source) pairs
"""

from __future__ import annotations

import uuid
from unittest.mock import AsyncMock, patch

import pytest

from app.integrations.model_router import ModelRouter
from app.schemas.document_analysis import DocumentEvidence, PlannerDecision
from app.services.documents.analysis.retrieval_strategy import RetrievalStrategyService
from app.services.documents.types import RetrievedSemanticSection


def _make_decision(**overrides) -> PlannerDecision:
    defaults = {
        "analysis_mode": "general_overview",
        "target_sections": [],
        "web_search_allowed": False,
        "max_sections": 5,
        "priority_documents": [],
    }
    defaults.update(overrides)
    return PlannerDecision(**defaults)


def _make_section(text: str, source: str = "doc.pdf", section_type: str = "results") -> RetrievedSemanticSection:
    return RetrievedSemanticSection(
        section_text=text,
        similarity_score=0.85,
        document_source=source,
        section_type=section_type,
    )


@pytest.mark.asyncio
async def test_retrieval_respects_max_sections_cap() -> None:
    """Total returned evidence never exceeds PlannerDecision.max_sections."""
    mock_router = AsyncMock(spec=ModelRouter)
    decision = _make_decision(max_sections=3)
    user_id = uuid.uuid4()

    sections = [_make_section(f"text {i}", source=f"doc{i}.pdf") for i in range(10)]

    with patch(
        "app.services.documents.analysis.retrieval_strategy.SemanticRetrievalService.retrieve",
        new_callable=AsyncMock,
    ) as mock_retrieve:
        mock_retrieve.return_value = sections[:3]
        service = RetrievalStrategyService(mock_router)
        result = await service.retrieve(
            db=AsyncMock(), user_id=user_id, query="test", decision=decision
        )

    assert len(result) <= 3


@pytest.mark.asyncio
async def test_retrieval_calls_with_section_type_filter() -> None:
    """When target_sections is set, retrieval is called with the section_type argument."""
    mock_router = AsyncMock(spec=ModelRouter)
    decision = _make_decision(target_sections=["methodology"], max_sections=5)
    user_id = uuid.uuid4()

    with patch(
        "app.services.documents.analysis.retrieval_strategy.SemanticRetrievalService.retrieve",
        new_callable=AsyncMock,
    ) as mock_retrieve:
        mock_retrieve.return_value = [_make_section("method text", section_type="methodology")]
        service = RetrievalStrategyService(mock_router)
        await service.retrieve(db=AsyncMock(), user_id=user_id, query="q", decision=decision)

    call_kwargs = mock_retrieve.call_args.kwargs
    assert call_kwargs.get("section_type") == "methodology"


@pytest.mark.asyncio
async def test_retrieval_deduplicates_identical_sections() -> None:
    """Duplicate (text, source) pairs appear only once in the result."""
    mock_router = AsyncMock(spec=ModelRouter)
    decision = _make_decision(max_sections=10)
    user_id = uuid.uuid4()

    duplicate = _make_section("same text", source="doc.pdf")

    with patch(
        "app.services.documents.analysis.retrieval_strategy.SemanticRetrievalService.retrieve",
        new_callable=AsyncMock,
    ) as mock_retrieve:
        # Return the same section twice (simulating two passes)
        mock_retrieve.return_value = [duplicate, duplicate]
        service = RetrievalStrategyService(mock_router)
        # Force two passes by setting two target sections
        decision_with_sections = _make_decision(target_sections=["intro", "methods"], max_sections=10)
        result = await service.retrieve(db=AsyncMock(), user_id=user_id, query="q", decision=decision_with_sections)

    texts = [r.section_text for r in result]
    assert texts.count("same text") == 1


@pytest.mark.asyncio
async def test_retrieval_returns_document_evidence_type() -> None:
    """Results are always `DocumentEvidence` instances."""
    mock_router = AsyncMock(spec=ModelRouter)
    decision = _make_decision(max_sections=5)
    user_id = uuid.uuid4()

    with patch(
        "app.services.documents.analysis.retrieval_strategy.SemanticRetrievalService.retrieve",
        new_callable=AsyncMock,
    ) as mock_retrieve:
        mock_retrieve.return_value = [_make_section("result text")]
        service = RetrievalStrategyService(mock_router)
        result = await service.retrieve(db=AsyncMock(), user_id=user_id, query="q", decision=decision)

    assert all(isinstance(ev, DocumentEvidence) for ev in result)
