import json

import structlog

from app.core.config import Settings
from app.core.exceptions import AppError
from app.integrations.model_router import ModelRequest, ModelRouter
from app.schemas.research import AnalyzedSource, ReasoningOutput, ResearchReport

logger = structlog.get_logger()

class SynthesisService:
    """Uses GPT-4.1 to generate the final structured output from reasoning blocks."""

    def __init__(self, settings: Settings, model_router: ModelRouter) -> None:
        self.settings = settings
        self.model_router = model_router
        self.deployment = settings.AZURE_DEPLOYMENT_SYNTHESIS

    async def synthesize(self, reasoning: ReasoningOutput, sources: list[AnalyzedSource], original_query: str) -> ResearchReport:
        """
        Takes the analytical reasoning output and the original query to produce a polished factual report.
        """
        # Exert strictly known sources into the report scope
        source_urls = [s.url for s in sorted(sources, key=lambda x: x.relevance_score, reverse=True)[:10]]

        system_prompt = (
            "You are an expert Research Synthesizer. Your job is to produce the final, official research report to answer the user's query.\n"
            "You will be given the deep reasoning outputs from the prior stage.\n"
            "Return EXACTLY this JSON format and nothing else:\n"
            "{\n"
            '  "summary": "Executive summary directly answering the query.",\n'
            '  "key_findings": ["Finding 1", "Finding 2"],\n'
            '  "comparative_analysis": "Discussion of trends, contradictions, and comparisons.",\n'
            '  "sources": []\n'
            "}\n"
            "Note: ensure the 'sources' array contains only the strictly provided Source URLs."
        )

        user_prompt = (
            f"Original Query: {original_query}\n\n"
            f"Reasoning Contradictions: {reasoning.contradictions}\n"
            f"Reasoning Trends: {reasoning.trends}\n"
            f"Reasoning Inferences: {reasoning.inferences}\n"
            f"Reasoning Summary: {reasoning.analytical_summary}\n\n"
            f"Source URLs to include strictly: {source_urls}"
        )

        model_request = ModelRequest(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.3, # Light touch creativity allowed for summarization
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

            report_data = json.loads(content.strip())

            # Auto-override the sources array to strictly inject our known URLs, preventing AI hallucination of sources
            report_data["sources"] = source_urls

            return ResearchReport(**report_data)
        except Exception as e:
            logger.error("synthesis_failed", query=original_query, error=str(e))
            raise AppError(502, "SYNTHESIS_FAILED", "Failed to synthesize final research report via AI provider", details=str(e)) from e
