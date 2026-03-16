import pytest
from unittest.mock import AsyncMock

from app.integrations.model_router import ModelRouter
from app.schemas.research_report import DiagramDecision, FinalResearchReport
from app.services.documents.analysis.diagram_decision import DiagramDecisionService


@pytest.fixture
def mock_model_router() -> AsyncMock:
    return AsyncMock(spec=ModelRouter)


@pytest.fixture
def service(mock_model_router: AsyncMock) -> DiagramDecisionService:
    return DiagramDecisionService(mock_model_router)


@pytest.fixture
def dummy_report() -> FinalResearchReport:
    json_str = '''{
        "research_summary": "Sum",
        "key_findings": ["F1"],
        "method_comparison": "Meth",
        "contradictions": "Con",
        "research_implications": "Imp",
        "conclusion": "Conc"
    }'''
    return FinalResearchReport.model_validate_json(json_str)


@pytest.mark.asyncio
async def test_diagram_decision_true(
    service: DiagramDecisionService, 
    mock_model_router: AsyncMock,
    dummy_report: FinalResearchReport
) -> None:
    json_resp = '''{
        "should_generate": true,
        "diagram_type": "workflow",
        "diagram_description": "A workflow diagram"
    }'''
    
    mock_resp = AsyncMock()
    mock_resp.content = json_resp
    mock_model_router.generate.return_value = mock_resp

    output = await service.decide_diagram(dummy_report)

    assert isinstance(output, DiagramDecision)
    assert output.should_generate is True
    assert output.diagram_type == "workflow"
    assert output.diagram_description == "A workflow diagram"
    
    # Check that diagram logic uses the correct text role per user requirement
    call_kwargs = mock_model_router.generate.call_args.kwargs
    assert call_kwargs["role"] == "webpage_analysis"


@pytest.mark.asyncio
async def test_diagram_decision_false(
    service: DiagramDecisionService, 
    mock_model_router: AsyncMock,
    dummy_report: FinalResearchReport
) -> None:
    json_resp = '''{
        "should_generate": false,
        "diagram_type": null,
        "diagram_description": null
    }'''
    
    mock_resp = AsyncMock()
    mock_resp.content = json_resp
    mock_model_router.generate.return_value = mock_resp

    output = await service.decide_diagram(dummy_report)

    assert output.should_generate is False
    assert output.diagram_type is None


@pytest.mark.asyncio
async def test_diagram_decision_soft_fails_on_invalid_json(
    service: DiagramDecisionService, 
    mock_model_router: AsyncMock,
    dummy_report: FinalResearchReport
) -> None:
    """Diagram decisions are fully optional and should softly return False on parsing errors."""
    mock_resp = AsyncMock()
    mock_resp.content = "Malformed JSON..."
    mock_model_router.generate.return_value = mock_resp

    output = await service.decide_diagram(dummy_report)

    assert output.should_generate is False
    assert output.diagram_type is None
    assert output.diagram_description is None
