"""
Research Synthesis Service for Phase 4 Step 4.
Converts heavily structured reasoning artifacts into a publication-grade report.
"""
import structlog

from app.core.exceptions import AppError
from app.integrations.model_router import ModelRequest, ModelRouter
from app.schemas.research_report import DeepReasoningOutput, FinalResearchReport
from app.services.documents.analysis.prompts import SYNTHESIS_SYSTEM_PROMPT

logger = structlog.get_logger()

class ResearchSynthesisService:
    """
    Uses GPT-4.1 (role="synthesis") to map the deep structural insights gathered
    by the reasoning models into a final, highly readable academic report.
    """

    def __init__(self, model_router: ModelRouter) -> None:
        self._model_router = model_router

    async def synthesize(self, reasoning: DeepReasoningOutput, original_query: str) -> FinalResearchReport:
        """
        Orchestrates the synthesis prompt.
        Accepts the DeepReasoningOutput to prevent hallucinated inferences.
        """
        user_prompt = (
            f"Original Query: {original_query}\n\n"
            "---- DEDUCTIVE REASONING DATA (PASS 1) ----\n"
            f"Evidence Anchors: {reasoning.initial_pass.evidence_anchors}\n"
            f"Inferences: {reasoning.initial_pass.inferences}\n"
            f"Analytical Summary: {reasoning.initial_pass.analytical_summary}\n\n"
            "---- CONTRADICTION REFINEMENT DATA (PASS 2) ----\n"
            f"Resolved Contradictions: {reasoning.refinement.resolved_contradictions}\n"
            f"Hard Tensions Remaining: {reasoning.refinement.hard_contradictions}\n"
            f"Refinement Summary: {reasoning.refinement.refinement_summary}\n"
        )

        req = ModelRequest(
            messages=[
                {"role": "system", "content": SYNTHESIS_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.2,  # Slight creativity allowed for prose formulation, but factual boundary held
        )

        try:
            response = await self._model_router.generate(req, role="synthesis")
            content = response.content.strip()

            if content.startswith("```json"):
                content = content[7:]
            elif content.startswith("```"):
                content = content[3:]
            if content.endswith("```"):
                content = content[:-3]

            return FinalResearchReport.model_validate_json(content.strip())
        except Exception as e:
            logger.error("synthesis_pipeline_failed", query=original_query, error=str(e))
            if isinstance(e, AppError):
                raise e
            raise AppError(502, "SYNTHESIS_FAILED", "Failed to synthesize final academic report", details=str(e)) from e
