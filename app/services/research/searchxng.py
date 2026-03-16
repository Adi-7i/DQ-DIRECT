import asyncio
from urllib.parse import urlencode

import httpx
import structlog

from app.core.config import Settings
from app.core.exceptions import AppError
from app.schemas.research import SearchResult

logger = structlog.get_logger()

class SearchXNGService:
    """Coordinates parallel searches against a local or remote SearchXNG instance."""

    def __init__(self, settings: Settings) -> None:
        self.base_url = settings.SEARCHXNG_BASE_URL.rstrip("/")
        self.timeout = settings.SEARCHXNG_TIMEOUT_SECONDS
        self.max_results = settings.SEARCHXNG_MAX_RESULTS

    async def search(self, subqueries: list[str]) -> list[SearchResult]:
        """
        Executes parallel searches across SearchXNG and normalizes the results.
        Enforces a hard cap of max_results globally across all subqueries.
        """
        if not subqueries:
            return []

        async with httpx.AsyncClient(timeout=self.timeout) as client:
            tasks = [self._execute_query(client, sq) for sq in subqueries]
            results_list = await asyncio.gather(*tasks, return_exceptions=True)

        all_results: list[SearchResult] = []
        urls_seen: set[str] = set()

        for res in results_list:
            if isinstance(res, BaseException):
                logger.warning("searchxng_query_failed", error=str(res))
                continue

            for item in res:
                if item.url not in urls_seen:
                    urls_seen.add(item.url)
                    all_results.append(item)
                    if len(all_results) >= self.max_results:
                        return all_results

        return all_results

    async def _execute_query(self, client: httpx.AsyncClient, query: str) -> list[SearchResult]:
        params = {
            "q": query,
            "format": "json"
        }
        url = f"{self.base_url}/search?{urlencode(params)}"

        try:
            response = await client.get(url)
            response.raise_for_status()
        except httpx.HTTPError as e:
            raise AppError(502, "SEARCH_ENGINE_ERROR", "SearchXNG failed to fulfill request", details=str(e)) from e

        data = response.json()
        raw_results = data.get("results", [])

        parsed_results = []
        for r in raw_results:
            try:
                # Ensure the fields exist before mapping safely
                if not r.get("url"):
                    continue
                parsed = SearchResult(
                    url=r.get("url", ""),
                    title=r.get("title") or "Untitled",
                    snippet=r.get("content") or "",
                    source=r.get("engine", "unknown")
                )
                parsed_results.append(parsed)
            except Exception as e:
                logger.debug("searchxng_parse_error", item=r, error=str(e))
                continue

        return parsed_results
