"""
Diagram Decision Service for Phase 4 Step 4.
Evaluates final reports to determine if visualization would enhance understanding.
"""
import structlog

from app.integrations.model_router import ModelRequest, ModelRouter
from app.schemas.research_report import DiagramDecision, FinalResearchReport
from app.services.documents.analysis.prompts import DIAGRAM_DECISION_PROMPT

logger = structlog.get_logger()

class DiagramDecisionService:
    """
    Uses DeepSeek-V3.1 (role="webpage_analysis") to perform a boolean structural check:
    Does this rigorous prose report materially benefit from being accompanied by a workflow/comparison chart?
    """

    def __init__(self, model_router: ModelRouter) -> None:
        self._model_router = model_router

    async def decide_diagram(self, report: FinalResearchReport) -> DiagramDecision:
        """
        Soft-failing evaluation. Returns a decision model.
        """
        user_prompt = (
            "Evaluate this finalized research report for structural complexity that warrants mapping.\n\n"
            f"Method Comparison Focus: {report.method_comparison}\n"
            f"Contradiction Focus: {report.contradictions}\n"
            f"Key Findings: {report.key_findings}\n"
            f"Conclusion: {report.conclusion}"
        )

        req = ModelRequest(
            messages=[
                {"role": "system", "content": DIAGRAM_DECISION_PROMPT},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.0,  # Pure logic gate
        )

        try:
            # Using the webpage_analysis role per plan, as it routes to DeepSeek-V3.1
            response = await self._model_router.generate(req, role="webpage_analysis")
            content = response.content.strip()

            if content.startswith("```json"):
                content = content[7:]
            elif content.startswith("```"):
                content = content[3:]
            if content.endswith("```"):
                content = content[:-3]

            return DiagramDecision.model_validate_json(content.strip())
        except Exception as e:
            # Explicit soft failure: Diagramming is strictly optional.
            # Don't fail a 25-second complex research trace just because the diagram decider failed to parse.
            logger.warning("diagram_decision_soft_fail", error=str(e))
            return DiagramDecision(
                should_generate=False,
                diagram_type=None,
                diagram_description=None
            )
