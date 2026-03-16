import pytest
from unittest.mock import AsyncMock

from app.core.exceptions import AppError
from app.integrations.model_router import ModelRouter
from app.schemas.research_report import DeepReasoningOutput, FinalResearchReport
from app.services.documents.analysis.research_synthesis import ResearchSynthesisService


@pytest.fixture
def mock_model_router() -> AsyncMock:
    return AsyncMock(spec=ModelRouter)


@pytest.fixture
def service(mock_model_router: AsyncMock) -> ResearchSynthesisService:
    return ResearchSynthesisService(mock_model_router)


@pytest.fixture
def dummy_reasoning_output() -> DeepReasoningOutput:
    # Build a fast dummy out of JSON to satisfy pydantic validation
    json_str = '''{
        "initial_pass": {
            "evidence_anchors": ["A"],
            "contradictions": [],
            "inferences": ["B"],
            "uncertainty_flags": [],
            "analytical_summary": "C"
        },
        "refinement": {
            "resolved_contradictions": [],
            "hard_contradictions": [],
            "refinement_summary": "D"
        }
    }'''
    return DeepReasoningOutput.model_validate_json(json_str)


@pytest.mark.asyncio
async def test_research_synthesis_happy_path(
    service: ResearchSynthesisService, 
    mock_model_router: AsyncMock,
    dummy_reasoning_output: DeepReasoningOutput
) -> None:
    json_resp = '''{
        "research_summary": "Sum",
        "key_findings": ["F1"],
        "method_comparison": "Meth",
        "contradictions": "Con",
        "research_implications": "Imp",
        "conclusion": "Conc"
    }'''
    
    mock_resp = AsyncMock()
    mock_resp.content = json_resp
    mock_model_router.generate.return_value = mock_resp

    output = await service.synthesize(dummy_reasoning_output, "Original Query")

    assert isinstance(output, FinalResearchReport)
    assert output.research_summary == "Sum"
    assert output.key_findings == ["F1"]
    assert mock_model_router.generate.call_count == 1
    
    # Check that synthesis uses the right role
    call_kwargs = mock_model_router.generate.call_args.kwargs
    assert call_kwargs["role"] == "synthesis"


@pytest.mark.asyncio
async def test_research_synthesis_strips_markdown(
    service: ResearchSynthesisService, 
    mock_model_router: AsyncMock,
    dummy_reasoning_output: DeepReasoningOutput
) -> None:
    json_resp = '''```json
    {
        "research_summary": "Sum",
        "key_findings": ["F1"],
        "method_comparison": "Meth",
        "contradictions": "Con",
        "research_implications": "Imp",
        "conclusion": "Conc"
    }
    ```'''
    
    mock_resp = AsyncMock()
    mock_resp.content = json_resp
    mock_model_router.generate.return_value = mock_resp

    output = await service.synthesize(dummy_reasoning_output, "Query")

    assert output.key_findings == ["F1"]


@pytest.mark.asyncio
async def test_research_synthesis_invalid_json_raises_apperror(
    service: ResearchSynthesisService, 
    mock_model_router: AsyncMock,
    dummy_reasoning_output: DeepReasoningOutput
) -> None:
    mock_resp = AsyncMock()
    mock_resp.content = "I am an AI, here is the text..."
    mock_model_router.generate.return_value = mock_resp

    with pytest.raises(AppError) as exc:
        await service.synthesize(dummy_reasoning_output, "Query")

    assert exc.value.status_code == 502
    assert exc.value.error_code == "SYNTHESIS_FAILED"
