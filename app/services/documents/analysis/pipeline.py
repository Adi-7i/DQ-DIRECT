"""
Document Intelligence Pipeline.

Orchestrates the five-stage semi-agentic investigation control layer:

  Stage 1 — Planner          : GPT-OSS-120B interprets the query
  Stage 2 — Retrieval         : Deterministic pgvector retrieval
  Stage 3 — Sufficiency       : DeepSeek-V3.1 evaluates evidence
  Stage 4 — Web Evidence      : Optional SearchXNG + DeepSeek scoring (dual-gated)
  Stage 5 — Evidence Merge    : DeepSeek-V3.1 merges and scores the context

Final output: `DocumentAnalysisContext` — a structured internal handoff object
ready for downstream reasoning (Phase 4 Step 4+).

This service does NOT generate final answers or perform synthesis.
"""

from __future__ import annotations

import uuid

import structlog
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings
from app.core.exceptions import AppError
from app.integrations.model_router import ModelRouter
from app.schemas.document_analysis import DocumentAnalysisContext, DocumentAnalysisRequest
from app.services.documents.analysis.evidence_merge import EvidenceMergeService
from app.services.documents.analysis.planner import DocumentAnalysisPlannerService
from app.services.documents.analysis.retrieval_strategy import RetrievalStrategyService
from app.services.documents.analysis.sufficiency import EvidenceSufficiencyService
from app.services.documents.analysis.web_evidence import WebEvidenceTriggerService

logger = structlog.get_logger()


class DocumentAnalysisPipeline:
    """
    Semi-agentic document intelligence control layer.

    Decides what to retrieve, how much to retrieve, whether web evidence is
    needed, and how to prepare context for downstream reasoning.

    All model calls are routed through the centralised `ModelRouter`.
    No LangChain, no direct deployment names.
    """

    def __init__(
        self,
        db: AsyncSession,
        settings: Settings,
        model_router: ModelRouter,
    ) -> None:
        self._db = db
        self._planner = DocumentAnalysisPlannerService(settings, model_router)
        self._retrieval = RetrievalStrategyService(model_router)
        self._sufficiency = EvidenceSufficiencyService(settings, model_router)
        self._web_trigger = WebEvidenceTriggerService(settings, model_router)
        self._merger = EvidenceMergeService(settings, model_router)

    async def execute(
        self,
        request: DocumentAnalysisRequest,
        user_id: uuid.UUID,
    ) -> DocumentAnalysisContext:
        """
        Runs the full five-stage document intelligence pipeline.

        Args:
            request:  Inbound `DocumentAnalysisRequest` with query and optional scope.
            user_id:  Authenticated user ID for retrieval scoping.

        Returns:
            `DocumentAnalysisContext` containing all decisions, evidence, and
            the merged reasoning-ready context string.

        Raises:
            AppError: propagated from any stage on hard failure.
        """
        query = request.query.strip()

        logger.info("document_analysis_pipeline_start", query=query, user_id=str(user_id))

        # ────────────────────────────────────────────────────────────────
        # Stage 1 — Planner
        #   GPT-OSS-120B decides analysis mode, target sections,
        #   retrieval depth, and web search gate.
        # ────────────────────────────────────────────────────────────────
        try:
            planner_decision = await self._planner.plan(request)
        except AppError:
            raise
        except Exception as exc:
            raise AppError(502, "PIPELINE_PLANNER_ERROR", "Pipeline failed at Stage 1 (Planner).", details=str(exc)) from exc

        logger.debug(
            "pipeline_stage1_complete",
            analysis_mode=planner_decision.analysis_mode,
            target_sections=planner_decision.target_sections,
            max_sections=planner_decision.max_sections,
            web_allowed=planner_decision.web_search_allowed,
        )

        # ────────────────────────────────────────────────────────────────
        # Stage 2 — Retrieval Strategy
        #   Deterministic pgvector retrieval driven by the planner decision.
        #   No model call.
        # ────────────────────────────────────────────────────────────────
        try:
            document_evidence = await self._retrieval.retrieve(
                db=self._db,
                user_id=user_id,
                query=query,
                decision=planner_decision,
            )
        except AppError:
            raise
        except Exception as exc:
            raise AppError(502, "PIPELINE_RETRIEVAL_ERROR", "Pipeline failed at Stage 2 (Retrieval).", details=str(exc)) from exc

        logger.debug("pipeline_stage2_complete", sections_retrieved=len(document_evidence))

        # ────────────────────────────────────────────────────────────────
        # Stage 3 — Evidence Sufficiency
        #   DeepSeek-V3.1 evaluates evidence quality and raises the
        #   web search flag when document evidence is insufficient.
        # ────────────────────────────────────────────────────────────────
        try:
            verdict = await self._sufficiency.evaluate(
                query=query,
                evidence=document_evidence,
            )
        except AppError:
            raise
        except Exception as exc:
            raise AppError(502, "PIPELINE_SUFFICIENCY_ERROR", "Pipeline failed at Stage 3 (Sufficiency).", details=str(exc)) from exc

        logger.debug(
            "pipeline_stage3_complete",
            sufficient=verdict.sufficient,
            needs_web=verdict.needs_web,
            reason=verdict.reason,
        )

        # ────────────────────────────────────────────────────────────────
        # Stage 4 — Optional Web Evidence Trigger
        #   Fires only when planner.web_search_allowed AND verdict.needs_web.
        #   Internally delegates to SearchXNGService + WebpageAnalysisService.
        # ────────────────────────────────────────────────────────────────
        try:
            web_evidence = await self._web_trigger.fetch(
                query=query,
                web_search_allowed=planner_decision.web_search_allowed,
                needs_web=verdict.needs_web,
            )
        except AppError:
            raise
        except Exception as exc:
            raise AppError(502, "PIPELINE_WEB_ERROR", "Pipeline failed at Stage 4 (Web Evidence).", details=str(exc)) from exc

        logger.debug("pipeline_stage4_complete", web_hits=len(web_evidence))

        # ────────────────────────────────────────────────────────────────
        # Stage 5 — Evidence Merge
        #   DeepSeek-V3.1 merges document + web evidence into a single
        #   reasoning-ready context string with a confidence estimate.
        # ────────────────────────────────────────────────────────────────
        try:
            merged_context, confidence = await self._merger.merge(
                query=query,
                document_evidence=document_evidence,
                web_evidence=web_evidence,
            )
        except AppError:
            raise
        except Exception as exc:
            raise AppError(502, "PIPELINE_MERGE_ERROR", "Pipeline failed at Stage 5 (Evidence Merge).", details=str(exc)) from exc

        logger.info(
            "document_analysis_pipeline_complete",
            user_id=str(user_id),
            doc_sections=len(document_evidence),
            web_hits=len(web_evidence),
            confidence=confidence,
        )

        return DocumentAnalysisContext(
            planner_decision=planner_decision,
            document_evidence=document_evidence,
            web_evidence=web_evidence,
            merged_context=merged_context,
            confidence=confidence,
        )
