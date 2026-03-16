"""
Evidence Merge Layer.

Uses DeepSeek-V3.1 (role="webpage_analysis") to merge document evidence and
web evidence into a single, reasoning-ready context string.

Responsibilities:
- Remove duplicate facts across document and web sources
- Trim low-value or promotional content
- Produce a clean, dense, markdown-formatted context block
- Estimate a confidence score (0.0–1.0) for the assembled evidence
"""

from __future__ import annotations

import json
import re

import structlog

from app.core.config import Settings
from app.core.exceptions import AppError
from app.integrations.model_router import ModelRequest, ModelRouter
from app.schemas.document_analysis import DocumentEvidence, WebEvidence

logger = structlog.get_logger()

_SYSTEM_PROMPT = """\
You are an Evidence Merge Specialist for an enterprise document analysis system.

Given document evidence and optional web evidence, produce:
1. A single, clean, reasoning-ready markdown context string that merges all evidence.
2. A confidence score between 0.0 and 1.0 reflecting overall evidence quality.

Merge rules:
- Remove duplicate facts that appear in both document and web sources.
- Trim low-value filler, promotional language, and SEO-style content.
- Preserve all concrete facts, figures, methods, and claims.
- Organise the output as structured markdown with clear section headers.
- Do not add conclusions or inferences — only synthesise and organise evidence.

Return EXACTLY this JSON and nothing else — no markdown fences:
{
  "merged_context": "<your merged markdown context>",
  "confidence": <float 0.0 to 1.0>
}

Confidence rubric:
- 0.9–1.0: rich, consistent, high-similarity document evidence with strong web corroboration
- 0.7–0.9: solid document evidence, minor gaps or partial web support
- 0.5–0.7: moderate evidence, noticeable coverage gaps or contradictions
- 0.3–0.5: weak evidence, heavy reliance on web or low-similarity document sections
- 0.0–0.3: very little or conflicting evidence
"""


class EvidenceMergeService:
    """
    Merges document + web evidence into a reasoning-ready context string.

    Model: DeepSeek-V3.1 via role="webpage_analysis".
    """

    _CONFIDENCE_FALLBACK: float = 0.4  # Used when model returns no parseable score

    def __init__(self, settings: Settings, model_router: ModelRouter) -> None:
        self._settings = settings
        self._model_router = model_router

    async def merge(
        self,
        query: str,
        document_evidence: list[DocumentEvidence],
        web_evidence: list[WebEvidence],
    ) -> tuple[str, float]:
        """
        Produces a merged context string and a confidence estimate.

        If both evidence lists are empty, returns a safe fallback without a model call.

        Args:
            query:             Original user query (used to anchor the merge prompt).
            document_evidence: Retrieved internal document sections.
            web_evidence:      Optionally fetched and scored web sources.

        Returns:
            A 2-tuple of (merged_context: str, confidence: float).

        Raises:
            AppError: on model failure or parse error.
        """
        if not document_evidence and not web_evidence:
            logger.warning("evidence_merge_empty_input", query=query)
            return (
                "No evidence was retrieved from documents or web sources.",
                0.0,
            )

        user_prompt = self._build_prompt(query, document_evidence, web_evidence)

        model_request = ModelRequest(
            messages=[
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.15,
        )

        try:
            response = await self._model_router.generate(model_request, role="webpage_analysis")
            return self._parse_response(response.content)
        except AppError:
            raise
        except Exception as exc:
            logger.error("evidence_merge_failed", query=query, error=str(exc))
            raise AppError(
                502,
                "EVIDENCE_MERGE_FAILED",
                "Evidence merge layer failed to produce a merged context.",
                details=str(exc),
            ) from exc

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _build_prompt(
        query: str,
        doc_evidence: list[DocumentEvidence],
        web_evidence: list[WebEvidence],
    ) -> str:
        doc_blocks: list[dict[str, str]] = [
            {
                "source": ev.document_source,
                "section": ev.section_type,
                "score": f"{ev.similarity_score:.3f}",
                "text": ev.section_text,
            }
            for ev in doc_evidence
        ]

        web_blocks: list[dict[str, str]] = [
            {
                "url": ev.url,
                "title": ev.title,
                "relevance": f"{ev.relevance_score:.3f}",
                "snippet": ev.snippet,
            }
            for ev in web_evidence
        ]

        return (
            f"Query: {query}\n\n"
            f"Document Evidence ({len(doc_blocks)} sections):\n"
            f"{json.dumps(doc_blocks, indent=2)}\n\n"
            f"Web Evidence ({len(web_blocks)} sources):\n"
            f"{json.dumps(web_blocks, indent=2)}"
        )

    @staticmethod
    def _parse_response(raw: str) -> tuple[str, float]:
        content = raw.strip()
        if content.startswith("```json"):
            content = content[7:]
        elif content.startswith("```"):
            content = content[3:]
        if content.endswith("```"):
            content = content[:-3]

        try:
            data = json.loads(content.strip())
            merged = str(data.get("merged_context", "")).strip()
            raw_confidence = data.get("confidence", EvidenceMergeService._CONFIDENCE_FALLBACK)
            confidence = float(max(0.0, min(1.0, raw_confidence)))
            if not merged:
                raise ValueError("merged_context field is empty")
            return merged, confidence
        except Exception as exc:
            raise AppError(
                502,
                "EVIDENCE_MERGE_PARSE_ERROR",
                "Evidence merge layer returned unparseable JSON.",
                details={"raw_content": raw[:500], "error": str(exc)},
            ) from exc
