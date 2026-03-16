import json

import structlog

from app.core.config import Settings
from app.integrations.model_router import ModelRequest, ModelRouter
from app.schemas.research import LongFormReport

logger = structlog.get_logger()

class ReportRefinementService:
    """
    Final polishing layer. Uses GPT-4.1 via strictly typed model_router to enhance the readability
    and academic tone of the structured report, while explicitly commanding zero factual deviation.
    """

    def __init__(self, settings: Settings, model_router: ModelRouter) -> None:
        self.settings = settings
        self.model_router = model_router
        # Reuse existing Synthesis deployment mapping for final polish pass
        self.deployment = settings.AZURE_DEPLOYMENT_SYNTHESIS

    async def refine(self, report: LongFormReport) -> LongFormReport:
        """
        Submits the text fields of the report for grammar and structural enhancement.
        Citations are stripped, held safely, and re-injected post-generation to prevent hallucination.
        """
        system_prompt = (
            "You are an elite academic editor. Review the provided JSON report sections and polish "
            "the text for clarity, grammar, and a professional, objective tone. "
            "CRITICAL: Do not invent facts, remove facts, or alter the meaning of the content. "
            "Return ONLY the requested JSON structure exactly."
        )

        user_prompt = (
            "Enhance the following text fields:\n"
            f"- Abstract: {report.abstract}\n"
            f"- Research Summary: {report.research_summary}\n"
            f"- Comparative Analysis: {report.comparative_analysis}\n\n"
            "Return this precise JSON structure:\n"
            "{\n"
            '  "abstract": "polished text",\n'
            '  "research_summary": "polished text",\n'
            '  "comparative_analysis": "polished text"\n'
            "}"
        )

        model_request = ModelRequest(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.1,  # Strictly factual polish
        )

        try:
            response = await self.model_router.generate(model_request, deployment=self.deployment)

            content = response.content.strip()
            if content.startswith("```json"):
                content = content[7:]
            elif content.startswith("```"):
                content = content[3:]
            if content.endswith("```"):
                content = content[:-3]

            polished_data = json.loads(content.strip())

            # Construct a pristine new object, injecting safe facts and polished prose
            refined_report = LongFormReport(
                title=report.title,
                abstract=polished_data.get("abstract", report.abstract),
                research_summary=polished_data.get("research_summary", report.research_summary),
                key_findings=report.key_findings, # Untouched
                comparative_analysis=polished_data.get("comparative_analysis", report.comparative_analysis),
                limitations=report.limitations, # Untouched
                future_directions=report.future_directions, # Untouched
                references=report.references # Safely preserved Citations
            )

            return refined_report

        except Exception as e:
            logger.warning("refinement_failed_falling_back_to_original", error=str(e))
            # On enhancement failure, fail soft and return the original architected report.
            return report
