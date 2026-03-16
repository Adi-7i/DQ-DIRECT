import json

import structlog

from app.core.config import Settings
from app.core.exceptions import AppError
from app.integrations.model_router import ModelRequest, ModelRouter
from app.schemas.research import AnalyzedSource, SearchResult

logger = structlog.get_logger()

class WebpageAnalysisService:
    """Uses DeepSeek V3.1 to filter out weak search results by assigning relevance scores."""

    def __init__(self, settings: Settings, model_router: ModelRouter) -> None:
        self.settings = settings
        self.model_router = model_router
        self.deployment = settings.AZURE_DEPLOYMENT_WEBPAGE_ANALYSIS

    async def analyze(self, sources: list[SearchResult]) -> list[AnalyzedSource]:
        """
        Determines the relevance of each source snippet.
        Drops sources scoring below 0.4 to prevent context pollution.
        """
        if not sources:
            return []

        # We construct a minimized JSON mapping to hold the sources to save context tokens
        sources_json = []
        for i, s in enumerate(sources):
            sources_json.append({
                "id": str(i),
                "title": s.title,
                "snippet": s.snippet,
                "domain": s.url.split("/")[2] if "://" in s.url else s.url
            })

        system_prompt = (
            "You are an expert Webpage and Content Analyzer. Given a list of search results, assign a relevance score between 0.0 and 1.0 to each source based heavily on its potential to contain deep, factual research data.\n"
            "Ignore highly promotional or SEO-spam domains.\n"
            "Return EXACTLY this JSON format and nothing else, mapping the source ID to its score:\n"
            "[\n"
            '  {"id": "0", "relevance_score": 0.95},\n'
            '  {"id": "1", "relevance_score": 0.30}\n'
            "]"
        )

        user_prompt = f"Sources:\n{json.dumps(sources_json, indent=2)}"

        model_request = ModelRequest(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.1,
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

            scores_data = json.loads(content.strip())
            score_map = {item["id"]: float(item["relevance_score"]) for item in scores_data}

            analyzed = []
            for i, s in enumerate(sources):
                score = score_map.get(str(i), 0.0)
                if score >= 0.4:
                    analyzed.append(AnalyzedSource(
                        **s.model_dump(),
                        relevance_score=score
                    ))

            # Sort descending by relevance score
            analyzed.sort(key=lambda x: x.relevance_score, reverse=True)
            return analyzed

        except Exception as e:
            logger.error("webpage_analysis_failed", error=str(e))
            raise AppError(502, "ANALYSIS_FAILED", "DeepSeek analysis of sources failed format parity", details=str(e)) from e
