import structlog

from app.core.config import Settings
from app.core.exceptions import AppError
from app.integrations.model_router import ModelRequest, ModelRouter
from app.schemas.research import ReasoningOutput

logger = structlog.get_logger()

class ReasoningService:
    """Uses DeepSeek R1-0528 to perform contradiction detection and deep deductive reasoning."""

    def __init__(self, settings: Settings, model_router: ModelRouter) -> None:
        self.settings = settings
        self.model_router = model_router
        self.deployment = settings.AZURE_DEPLOYMENT_REASONING

    async def reason(self, context: str, original_query: str) -> ReasoningOutput:
        """
        Executes a rigorous reasoning loop over the built context.
        """
        system_prompt = (
            "You are a Deep Reasoning Engine. Analyze the provided context document to answer the original user query.\n"
            "Identify any contradictions carefully.\n"
            "Identify overarching trends.\n"
            "Form logical inferences that are not explicitly stated.\n"
            "Return EXACTLY this JSON format and nothing else:\n"
            "{\n"
            '  "contradictions": ["Contradiction 1", "Contradiction 2"],\n'
            '  "trends": ["Trend 1"],\n'
            '  "inferences": ["Inference 1"],\n'
            '  "analytical_summary": "A deep analytical synthesis of your deductive findings."\n'
            "}"
        )

        user_prompt = f"Original Query: {original_query}\n\nContext:\n{context}"

        model_request = ModelRequest(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.2, # Low temp for deterministic inferences
        )

        try:
            # We pass use_reasoning=True to signal downstream logical fallback routing if needed natively
            response = await self.model_router.generate(model_request, use_reasoning=True, deployment=self.deployment)

            content = response.content.strip()
            if content.startswith("```json"):
                content = content[7:]
            elif content.startswith("```"):
                content = content[3:]
            if content.endswith("```"):
                content = content[:-3]

            return ReasoningOutput.model_validate_json(content.strip())
        except Exception as e:
            logger.error("reasoning_failed", query=original_query, error=str(e))
            raise AppError(502, "REASONING_FAILED", "Deep reasoning engine inference step failed", details=str(e)) from e
