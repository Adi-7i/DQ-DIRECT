import uuid
from unittest.mock import AsyncMock

from app.core.config import get_settings
from app.integrations.model_router import ModelRouter
from app.models.research_query import ResearchQuery
from app.schemas.research import ResearchQueryRequest, PlannerOutput, ResearchReport, ReasoningOutput
from app.services.research.pipeline import ResearchPipeline

async def test_pipeline_execution_transitions():
    """Verify that the ResearchPipeline orchestrator handles all 7 stage transitions and commits safely."""
    settings = get_settings()
    mock_db = AsyncMock()
    from unittest.mock import MagicMock
    mock_db.add = MagicMock()
    mock_router = AsyncMock(spec=ModelRouter)
    
    pipeline = ResearchPipeline(db=mock_db, settings=settings, model_router=mock_router)
    
    # Intercept all service bounds
    pipeline.planner.plan = AsyncMock(return_value=PlannerOutput(
        intent="test intent", subqueries=[], search_plan="test plan"
    ))
    pipeline.searchxng.search = AsyncMock(return_value=[])
    pipeline.analyzer.analyze = AsyncMock(return_value=[])
    pipeline.embedder.embed_sources = AsyncMock(return_value=[])
    pipeline.context_builder.build = AsyncMock(return_value="test context")
    
    pipeline.reasoner.reason = AsyncMock(return_value=ReasoningOutput(
        contradictions=[], trends=[], inferences=[], analytical_summary="Reasoning done"
    ))
    pipeline.synthesizer.synthesize = AsyncMock(return_value=ResearchReport(
        summary="Final summary", key_findings=["Test"], comparative_analysis="Test", sources=[]
    ))
    
    # Mock DB Query Row
    query_id = uuid.uuid4()
    user_id = uuid.uuid4()
    query_record = ResearchQuery(id=query_id, user_id=user_id, query_text="What is AI?", status="PENDING")
    request = ResearchQueryRequest(query="What is AI?")
    
    report, plan = await pipeline.execute(request, query_record)
    
    # Assert final interface matches Pydantic domain outputs
    assert isinstance(report, ResearchReport)
    assert report.summary == "Final summary"
    
    # Assert pipeline transitions finished at COMPLETED state
    assert query_record.status == "COMPLETED"
    assert query_record.result_summary == "Final summary"
    
    # Assert orchestrator committed state to DB for every pipeline boundary transition
    assert mock_db.commit.call_count >= 7
