import pytest
from unittest.mock import AsyncMock

from app.core.exceptions import AppError
from app.integrations.model_router import ModelRouter
from app.schemas.research_report import DeepReasoningOutput
from app.services.documents.analysis.deep_reasoning import DeepReasoningService


@pytest.fixture
def mock_model_router() -> AsyncMock:
    return AsyncMock(spec=ModelRouter)


@pytest.fixture
def service(mock_model_router: AsyncMock) -> DeepReasoningService:
    return DeepReasoningService(mock_model_router)


@pytest.mark.asyncio
async def test_deep_reasoning_happy_path_with_refinement(service: DeepReasoningService, mock_model_router: AsyncMock) -> None:
    # Pass 1: returns tensions
    pass1_json = '''{
        "evidence_anchors": ["Fact 1"],
        "contradictions": ["Tension A vs B"],
        "inferences": ["Inf 1"],
        "uncertainty_flags": ["Missing data"],
        "analytical_summary": "Summary 1"
    }'''

    # Pass 2: refinement
    pass2_json = '''{
        "resolved_contradictions": ["Tension A vs B was just phrasing"],
        "hard_contradictions": [],
        "refinement_summary": "Summary 2"
    }'''

    # Mock responses for the two sequential generate() calls
    mock_resp1 = AsyncMock()
    mock_resp1.content = pass1_json
    mock_resp2 = AsyncMock()
    mock_resp2.content = pass2_json

    mock_model_router.generate.side_effect = [mock_resp1, mock_resp2]

    output = await service.reason("Context here", "Query here")

    assert isinstance(output, DeepReasoningOutput)
    assert output.initial_pass.evidence_anchors == ["Fact 1"]
    assert output.refinement.resolved_contradictions == ["Tension A vs B was just phrasing"]
    assert mock_model_router.generate.call_count == 2


@pytest.mark.asyncio
async def test_deep_reasoning_fast_tracks_when_no_tensions(service: DeepReasoningService, mock_model_router: AsyncMock) -> None:
    # Pass 1: NO tensions
    pass1_json = '''{
        "evidence_anchors": ["Fact 1"],
        "contradictions": [],
        "inferences": [],
        "uncertainty_flags": [],
        "analytical_summary": "All good"
    }'''

    mock_resp = AsyncMock()
    mock_resp.content = pass1_json
    mock_model_router.generate.return_value = mock_resp

    output = await service.reason("Context", "Query")

    # Only one call should be made
    assert mock_model_router.generate.call_count == 1
    assert output.refinement.hard_contradictions == []
    assert "No explicit contradictions" in output.refinement.refinement_summary


@pytest.mark.asyncio
async def test_deep_reasoning_strips_markdown_fences(service: DeepReasoningService, mock_model_router: AsyncMock) -> None:
    pass1_json = '''```json
    {
        "evidence_anchors": [],
        "contradictions": [],
        "inferences": [],
        "uncertainty_flags": [],
        "analytical_summary": "Summary"
    }
    ```'''

    mock_resp = AsyncMock()
    mock_resp.content = pass1_json
    mock_model_router.generate.return_value = mock_resp

    output = await service.reason("Context", "Query")

    assert output.initial_pass.analytical_summary == "Summary"


@pytest.mark.asyncio
async def test_deep_reasoning_handles_invalid_json(service: DeepReasoningService, mock_model_router: AsyncMock) -> None:
    mock_resp = AsyncMock()
    mock_resp.content = "Not JSON"
    mock_model_router.generate.return_value = mock_resp

    with pytest.raises(AppError) as exc:
        await service.reason("Context", "Query")

    assert exc.value.status_code == 502
    assert exc.value.error_code == "DEEP_REASONING_FAILED"
