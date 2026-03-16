"""
Evidence Sufficiency Evaluator.

Uses DeepSeek-V3.1 (role="context_builder") to assess whether the retrieved
document evidence can adequately answer the user's query, or whether external
web evidence is needed to fill gaps.
"""

from __future__ import annotations

import json

import structlog

from app.core.config import Settings
from app.core.exceptions import AppError
from app.integrations.model_router import ModelRequest, ModelRouter
from app.schemas.document_analysis import DocumentEvidence, SufficiencyVerdict

logger = structlog.get_logger()

_SYSTEM_PROMPT = """\
You are an Evidence Sufficiency Evaluator for an enterprise document analysis system.

Your task: assess whether the provided document evidence is strong enough to answer
the user's query without requiring external web sources.

Evaluate for:
1. Coverage — does the evidence address the core question?
2. Depth — is there enough factual detail to support reasoning?
3. Contradiction — are there major conflicting claims that weaken confidence?

Return EXACTLY this JSON and nothing else — no markdown fences:
{
  "sufficient": <true|false>,
  "needs_web": <true|false>,
  "reason": "<one concise sentence explaining your verdict>"
}

Rules:
- sufficient=true means the document evidence can support a reasonable analysis.
- needs_web=true means external sources would meaningfully improve the answer.
- If sufficient=true you MAY still set needs_web=true when external corroboration adds value.
- If sufficient=false, always set needs_web=true.
- Prefer needs_web=false unless there is a clear evidence gap.
"""


class EvidenceSufficiencyService:
    """
    Evaluates whether retrieved document evidence is sufficient for analysis.

    Model: DeepSeek-V3.1 via role="context_builder".
    """

    def __init__(self, settings: Settings, model_router: ModelRouter) -> None:
        self._settings = settings
        self._model_router = model_router

    async def evaluate(
        self,
        query: str,
        evidence: list[DocumentEvidence],
    ) -> SufficiencyVerdict:
        """
        Produces a `SufficiencyVerdict` for the given query and retrieved evidence.

        If no evidence was retrieved, immediately returns an insufficient verdict
        without making a model call, to avoid burning tokens on an empty context.

        Args:
            query:    Original user query.
            evidence: Retrieved document sections from the retrieval strategy layer.

        Returns:
            SufficiencyVerdict with three fields: sufficient, needs_web, reason.

        Raises:
            AppError: on model failure or parse error.
        """
        if not evidence:
            logger.debug("sufficiency_short_circuit_no_evidence", query=query)
            return SufficiencyVerdict(
                sufficient=False,
                needs_web=True,
                reason="No document evidence was retrieved; external sources are required.",
            )

        evidence_text = self._format_evidence(evidence)
        user_prompt = f"Query: {query}\n\nDocument Evidence:\n{evidence_text}"

        model_request = ModelRequest(
            messages=[
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.1,
        )

        try:
            response = await self._model_router.generate(model_request, role="context_builder")
            return self._parse_response(response.content)
        except AppError:
            raise
        except Exception as exc:
            logger.error("sufficiency_evaluation_failed", query=query, error=str(exc))
            raise AppError(
                502,
                "SUFFICIENCY_EVAL_FAILED",
                "Evidence sufficiency evaluator failed.",
                details=str(exc),
            ) from exc

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _format_evidence(evidence: list[DocumentEvidence]) -> str:
        """Formats evidence sections into a numbered digest for the model prompt."""
        lines: list[str] = []
        for i, ev in enumerate(evidence, start=1):
            lines.append(
                f"[{i}] Source: {ev.document_source} | Section: {ev.section_type} "
                f"| Score: {ev.similarity_score:.3f}\n{ev.section_text}\n"
            )
        return "\n".join(lines)

    @staticmethod
    def _parse_response(raw: str) -> SufficiencyVerdict:
        content = raw.strip()
        if content.startswith("```json"):
            content = content[7:]
        elif content.startswith("```"):
            content = content[3:]
        if content.endswith("```"):
            content = content[:-3]

        try:
            return SufficiencyVerdict.model_validate_json(content.strip())
        except Exception as exc:
            raise AppError(
                502,
                "SUFFICIENCY_PARSE_ERROR",
                "Sufficiency evaluator returned unparseable JSON.",
                details={"raw_content": raw[:500], "error": str(exc)},
            ) from exc
