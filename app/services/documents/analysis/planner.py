"""
Document Analysis Planner.

Uses GPT-OSS-120B (role="planner") to interpret a document-oriented query
and produce a structured `PlannerDecision` that drives downstream retrieval
and evidence collection.
"""

from __future__ import annotations

import json

import structlog

from app.core.config import Settings
from app.core.exceptions import AppError
from app.integrations.model_router import ModelRequest, ModelRouter
from app.schemas.document_analysis import DocumentAnalysisRequest, PlannerDecision

logger = structlog.get_logger()

_SYSTEM_PROMPT = """\
You are an expert Document Analysis Planner operating within an enterprise knowledge system.

Given a user's analytical question and optional document scope constraints, produce a precise
investigation plan to guide semantic retrieval from a private document corpus.

Return EXACTLY this JSON format and nothing else — no markdown fences, no commentary:
{
  "analysis_mode": "<single_document|cross_document_compare|deep_section_analysis|general_overview>",
  "target_sections": ["<section_label>", "..."],
  "web_search_allowed": <true|false>,
  "max_sections": <integer between 1 and 50>,
  "priority_documents": ["<uuid>", "..."]
}

Rules:
- analysis_mode: choose the approach that best fits the query.
- target_sections: semantic section labels such as "methodology", "results", "abstract",
  "introduction", "conclusion", "discussion", "references". Leave empty [] for general retrieval.
- web_search_allowed: set true ONLY when the question is unlikely to be fully answered
  by the private corpus alone (e.g. requires current events, external benchmarks).
- max_sections: depth of retrieval — use 5 for quick queries, up to 20 for complex comparisons.
- priority_documents: list only the UUIDs passed in the request that are most relevant;
  pass [] to search all available documents.
"""


class DocumentAnalysisPlannerService:
    """
    Interprets the user's document query and produces a structured retrieval plan.

    Model: GPT-OSS-120B via role="planner".
    """

    def __init__(self, settings: Settings, model_router: ModelRouter) -> None:
        self._settings = settings
        self._model_router = model_router

    async def plan(self, request: DocumentAnalysisRequest) -> PlannerDecision:
        """
        Produces a `PlannerDecision` from the user's query and scope constraints.

        Raises:
            AppError: if the model call fails or returns unparseable JSON.
        """
        document_ids_hint = (
            [str(doc_id) for doc_id in request.document_ids]
            if request.document_ids
            else []
        )

        user_prompt = (
            f"Query: {request.query}\n"
            f"Available document IDs (may be empty for full-corpus search): {json.dumps(document_ids_hint)}\n"
            f"Requested max sections (default hint): {request.max_sections}"
        )

        model_request = ModelRequest(
            messages=[
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.1,  # Near-deterministic for structured planning
        )

        try:
            response = await self._model_router.generate(model_request, role="planner")
            return self._parse_response(response.content)
        except AppError:
            raise
        except Exception as exc:
            logger.error("document_analysis_planner_failed", query=request.query, error=str(exc))
            raise AppError(
                502,
                "DOC_PLANNER_FAILED",
                "Document analysis planner failed to produce a valid plan.",
                details=str(exc),
            ) from exc

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _parse_response(raw: str) -> PlannerDecision:
        """Strips optional markdown fences then validates the JSON into a PlannerDecision."""
        content = raw.strip()
        if content.startswith("```json"):
            content = content[7:]
        elif content.startswith("```"):
            content = content[3:]
        if content.endswith("```"):
            content = content[:-3]

        try:
            return PlannerDecision.model_validate_json(content.strip())
        except Exception as exc:
            raise AppError(
                502,
                "DOC_PLANNER_PARSE_ERROR",
                "Planner returned a response that could not be parsed as PlannerDecision.",
                details={"raw_content": raw[:500], "error": str(exc)},
            ) from exc
