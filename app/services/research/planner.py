import structlog

from app.core.config import Settings
from app.core.exceptions import AppError
from app.integrations.model_router import ModelRequest, ModelRouter
from app.schemas.research import PlannerOutput, ResearchQueryRequest

logger = structlog.get_logger()

class QueryPlannerService:
    """Uses GPT-OSS-120B to interpret the query and generate a structured search plan."""

    def __init__(self, settings: Settings, model_router: ModelRouter) -> None:
        self.settings = settings
        self.model_router = model_router
        self.deployment = settings.AZURE_DEPLOYMENT_PLANNER

    async def plan(self, request: ResearchQueryRequest) -> PlannerOutput:
        system_prompt = (
            "You are an expert enterprise research planner. Your job is to analyze the user's overarching query and output a structured JSON response to guide a deep internet search.\n"
            "Return EXACTLY this JSON format and nothing else. No markdown wrappers if you can avoid it:\n"
            "{\n"
            '  "intent": "The overarching intent of the user\'s query",\n'
            '  "subqueries": ["specific search query 1", "specific search query 2", "specific search query 3"],\n'
            '  "search_plan": "A strategic, high-level analytical plan to connect findings from the subqueries"\n'
            "}\n"
            f"Expected Depth: {request.depth or 'comprehensive'}\n"
            f"Response Language Intent: {request.language or 'en'}\n"
        )

        user_prompt = f"Query: {request.query}"

        model_request = ModelRequest(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.2, # Low temp for deterministic planning orchestration
        )

        try:
            response = await self.model_router.generate(model_request, deployment=self.deployment)

            # Substring extraction to gracefully handle markdown code blocks
            content = response.content.strip()
            if content.startswith("```json"):
                content = content[7:]
            elif content.startswith("```"):
                content = content[3:]
            if content.endswith("```"):
                content = content[:-3]

            return PlannerOutput.model_validate_json(content.strip())
        except Exception as e:
            logger.error("planner_failed", query=request.query, error=str(e))
            raise AppError(502, "PLANNER_FAILED", "Failed to generate a research plan via AI provider", details=str(e)) from e
