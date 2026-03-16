import structlog

from app.core.config import Settings
from app.core.exceptions import AppError
from app.integrations.model_router import ModelRequest, ModelRouter
from app.schemas.research import EmbeddedSource, PlannerOutput

logger = structlog.get_logger()

class ContextBuilderService:
    """Uses DeepSeek V3.1 to merge the strongest source findings into a structured context string."""

    def __init__(self, settings: Settings, model_router: ModelRouter) -> None:
        self.settings = settings
        self.model_router = model_router
        self.deployment = settings.AZURE_DEPLOYMENT_CONTEXT_BUILDER

    async def build(self, sources: list[EmbeddedSource], planner_output: PlannerOutput) -> str:
        """
        Builds a single logical, dense markdown context out of scattered embeddings.
        Takes top 8 sources to fit comfortably within context limits.
        """
        if not sources:
            return "No relevant sources found."

        top_sources = sorted(sources, key=lambda x: x.relevance_score, reverse=True)[:8]

        sources_text = ""
        for i, s in enumerate(top_sources, start=1):
            sources_text += f"\n[Source {i}] {s.title}\nURL: {s.url}\nExcerpt: {s.snippet}\n"

        system_prompt = (
            "You are an expert Context Builder. Your job is to take a set of highly relevant search results and synthesize a clean, factual markdown context document.\n"
            "This context document will be passed to a deep reasoning engine.\n"
            "Remove noise, combine duplicate facts, and cleanly layout the core factual claims.\n"
            "Do not draw conclusions or infer — just organize the strict evidence."
        )

        user_prompt = (
            f"Original Intent: {planner_output.intent}\n"
            f"Search Plan: {planner_output.search_plan}\n\n"
            f"Retrieved Excerpts:\n{sources_text}"
        )

        model_request = ModelRequest(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.2, # Extremely deterministic for pure fact synthesis
        )

        try:
            response = await self.model_router.generate(model_request, deployment=self.deployment)
            return response.content
        except Exception as e:
            logger.error("context_builder_failed", error=str(e))
            raise AppError(502, "CONTEXT_BUILD_FAILED", "Failed to build logical research context string", details=str(e)) from e
