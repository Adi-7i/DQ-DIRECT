from unittest.mock import AsyncMock

from app.core.config import get_settings
from app.integrations.model_router import ModelRouter, ModelResponse
from app.schemas.research import ResearchQueryRequest, PlannerOutput
from app.services.research.planner import QueryPlannerService

async def test_planner_success():
    """Verify the QueryPlannerService correctly parses GPT-OSS-120B json outputs."""
    settings = get_settings()
    mock_router = AsyncMock(spec=ModelRouter)
    
    mock_json = '{"intent": "Find AI news", "subqueries": ["AI news 2026", "Latest in LLMs"], "search_plan": "Search widely"}'
    mock_router.generate.return_value = ModelResponse(
        content=mock_json,
        usage={"total_tokens": 100},
        raw_response={}
    )
    
    planner = QueryPlannerService(settings, mock_router)
    request = ResearchQueryRequest(query="What is the latest AI news?")
    
    result = await planner.plan(request)
    
    assert isinstance(result, PlannerOutput)
    assert result.intent == "Find AI news"
    assert len(result.subqueries) == 2
    mock_router.generate.assert_called_once()
    
    call_kwargs = mock_router.generate.call_args.kwargs
    assert call_kwargs.get("deployment") == settings.AZURE_DEPLOYMENT_PLANNER
