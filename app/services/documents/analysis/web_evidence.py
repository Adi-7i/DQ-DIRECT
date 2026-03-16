"""
Optional Web Evidence Trigger.

Delegates to the existing SearchXNGService and WebpageAnalysisService.
Only activated when BOTH the planner permits web search AND the
sufficiency layer determines it is needed.

No new model roles are introduced here; model calls happen
inside WebpageAnalysisService (role="webpage_analysis").
"""

from __future__ import annotations

import structlog

from app.core.config import Settings
from app.core.exceptions import AppError
from app.integrations.model_router import ModelRouter
from app.schemas.document_analysis import WebEvidence
from app.services.research.searchxng import SearchXNGService
from app.services.research.webpage_analysis import WebpageAnalysisService

logger = structlog.get_logger()


class WebEvidenceTriggerService:
    """
    Conditionally fetches and scores web evidence via SearchXNG + DeepSeek.

    Instantiates the existing SearchXNGService and WebpageAnalysisService
    internally; these stable services are NOT modified.
    """

    def __init__(self, settings: Settings, model_router: ModelRouter) -> None:
        self._searchxng = SearchXNGService(settings=settings)
        self._analyzer = WebpageAnalysisService(settings=settings, model_router=model_router)

    async def fetch(
        self,
        query: str,
        web_search_allowed: bool,
        needs_web: bool,
    ) -> list[WebEvidence]:
        """
        Conditionally executes a web search and returns scored `WebEvidence` objects.

        Both `web_search_allowed` (planner gate) AND `needs_web` (sufficiency gate)
        must be True for any external requests to be made.

        Args:
            query:              User query, used as the web search term.
            web_search_allowed: Planner decision gate.
            needs_web:          Sufficiency evaluator gate.

        Returns:
            List of `WebEvidence` objects, or an empty list if either gate is False.

        Raises:
            AppError: if the search engine or analysis step fails.
        """
        if not (web_search_allowed and needs_web):
            logger.debug(
                "web_evidence_skipped",
                web_search_allowed=web_search_allowed,
                needs_web=needs_web,
            )
            return []

        logger.info("web_evidence_triggered", query=query)

        try:
            raw_results = await self._searchxng.search(subqueries=[query])
            analyzed = await self._analyzer.analyze(sources=raw_results)
        except AppError:
            raise
        except Exception as exc:
            logger.error("web_evidence_fetch_failed", query=query, error=str(exc))
            raise AppError(
                502,
                "WEB_EVIDENCE_FAILED",
                "Web evidence retrieval or analysis step failed.",
                details=str(exc),
            ) from exc

        web_hits = [
            WebEvidence(
                url=source.url,
                title=source.title,
                snippet=source.snippet,
                source=source.source,
                relevance_score=source.relevance_score,
            )
            for source in analyzed
        ]

        logger.debug("web_evidence_collected", count=len(web_hits))
        return web_hits
