import pytest
from unittest.mock import AsyncMock, patch

from app.integrations.model_router import ModelRouter
from app.schemas.document_analysis import DocumentAnalysisContext, PlannerDecision
from app.schemas.research_report import (
    DeepReasoningOutput,
    DiagramDecision,
    FinalResearchReport,
    ResearchIntelligenceResult
)
from app.services.documents.analysis.research_report_service import ResearchReportService

@pytest.fixture
def mock_model_router() -> AsyncMock:
    return AsyncMock(spec=ModelRouter)

@pytest.fixture
def service(mock_model_router: AsyncMock) -> ResearchReportService:
    return ResearchReportService(mock_model_router)

@pytest.fixture
def dummy_context() -> DocumentAnalysisContext:
    return DocumentAnalysisContext(
        planner_decision=PlannerDecision(
            analysis_mode="general_overview",
            target_sections=[],
            web_search_allowed=False,
            max_sections=5,
            priority_documents=[]
        ),
        merged_context="Merged evidence text...",
        confidence=0.95
    )


@pytest.mark.asyncio
async def test_research_report_service_happy_path(
    service: ResearchReportService,
    dummy_context: DocumentAnalysisContext
) -> None:
    # We will mock the three sub-services cleanly to simulate pure orchestration
    
    dummy_reasoning = DeepReasoningOutput.model_validate_json('''{"initial_pass": {"evidence_anchors": ["A"], "contradictions": [], "inferences": [], "uncertainty_flags": [], "analytical_summary": "B"}, "refinement": {"resolved_contradictions": [], "hard_contradictions": [], "refinement_summary": "C"}}''')
    
    dummy_report = FinalResearchReport.model_validate_json('''{"research_summary": "S", "key_findings": ["F"], "method_comparison": "M", "contradictions": "C", "research_implications": "I", "conclusion": "C"}''')
    
    dummy_diagram = DiagramDecision(should_generate=True, diagram_type="workflow", diagram_description="W")

    with patch.object(service.reasoner, 'reason', new_callable=AsyncMock) as mock_reason, \
         patch.object(service.synthesizer, 'synthesize', new_callable=AsyncMock) as mock_synth, \
         patch.object(service.diagram_decider, 'decide_diagram', new_callable=AsyncMock) as mock_diag:
         
         mock_reason.return_value = dummy_reasoning
         mock_synth.return_value = dummy_report
         mock_diag.return_value = dummy_diagram

         result = await service.execute(dummy_context, "Original query")

         assert isinstance(result, ResearchIntelligenceResult)
         assert result.reasoning_output == dummy_reasoning
         assert result.final_report == dummy_report
         assert result.diagram == dummy_diagram
         assert result.confidence == 0.95 # Passed through correctly
         
         # Verification of pipeline flow calls
         mock_reason.assert_called_once_with("Merged evidence text...", "Original query")
         mock_synth.assert_called_once_with(dummy_reasoning, "Original query")
         mock_diag.assert_called_once_with(dummy_report)
