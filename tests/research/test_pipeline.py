import uuid
from unittest.mock import AsyncMock

from app.core.config import get_settings
from app.integrations.model_router import ModelRouter
from app.models.research_query import ResearchQuery
from app.schemas.research import PlannerOutput, ReasoningOutput, ResearchQueryRequest, ResearchReport
from app.services.research.pipeline import ResearchPipeline


async def test_pipeline_execution_transitions() -> None:
    """Verify that the ResearchPipeline orchestrator handles all 7 stage transitions and commits safely."""
    settings = get_settings()
    mock_db = AsyncMock()
    from unittest.mock import MagicMock
    mock_db.add = MagicMock()
    mock_router = AsyncMock(spec=ModelRouter)

    pipeline = ResearchPipeline(db=mock_db, settings=settings, model_router=mock_router)

    # Intercept all service bounds
    pipeline.planner.plan = AsyncMock(return_value=PlannerOutput(              # type: ignore[method-assign]
        intent="test intent", subqueries=[], search_plan="test plan"
    ))
    pipeline.searchxng.search = AsyncMock(return_value=[])                     # type: ignore[method-assign]
    pipeline.analyzer.analyze = AsyncMock(return_value=[])                     # type: ignore[method-assign]
    pipeline.embedder.embed_sources = AsyncMock(return_value=[])               # type: ignore[method-assign]
    pipeline.context_builder.build = AsyncMock(return_value="test context")    # type: ignore[method-assign]

    pipeline.reasoner.reason = AsyncMock(return_value=ReasoningOutput(         # type: ignore[method-assign]
        contradictions=[], trends=[], inferences=[], analytical_summary="Reasoning done"
    ))
    pipeline.synthesizer.synthesize = AsyncMock(return_value=ResearchReport(   # type: ignore[method-assign]
        summary="Final summary", key_findings=["Test"], comparative_analysis="Test", sources=[]
    ))
    pipeline.refiner.refine = AsyncMock(side_effect=lambda x: x)               # type: ignore[method-assign]
    pipeline.pdf_exporter.generate = MagicMock(return_value="/tmp/test.pdf")   # type: ignore[method-assign]

    # Mock DB Query Row
    query_id = uuid.uuid4()
    user_id = uuid.uuid4()
    query_record = ResearchQuery(id=query_id, user_id=user_id, query_text="What is AI?", status="PENDING")
    request = ResearchQueryRequest(query="What is AI?")

    report, plan, quality, export = await pipeline.execute(request, query_record)

    # Assert final interface matches Pydantic domain outputs
    from app.schemas.research import LongFormReport
    assert isinstance(report, LongFormReport)
    assert report.research_summary == "Final summary"

    # Assert pipeline transitions finished at COMPLETED state
    assert query_record.status == "COMPLETED"
    assert query_record.result_summary == report.abstract

    # Assert orchestrator committed state to DB for every pipeline boundary transition
    assert mock_db.commit.call_count >= 7
