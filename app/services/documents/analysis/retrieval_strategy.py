"""
Retrieval Strategy Layer.

Pure deterministic service — no model call.

Translates a `PlannerDecision` into concrete retrieval calls against the
existing `SemanticRetrievalService`, applying section filtering, document
filtering, and the planner-specified max_sections cap.
"""

from __future__ import annotations

import uuid

import structlog
from sqlalchemy.ext.asyncio import AsyncSession

from app.integrations.model_router import ModelRouter
from app.schemas.document_analysis import DocumentEvidence, PlannerDecision
from app.services.documents.retrieval import SemanticRetrievalService

logger = structlog.get_logger()


class RetrievalStrategyService:
    """
    Translates a planner decision into one or more targeted semantic retrievals.

    Delegation strategy:
    - If the planner specified priority_documents, retrieve per-document then merge.
    - If target_sections are specified, run one retrieval pass per section type.
    - Otherwise, run a single broad retrieval up to max_sections.
    - Deduplication is performed on (section_text, document_source) identity.
    - The max_sections limit from the planner is always enforced as a hard cap.
    """

    def __init__(self, model_router: ModelRouter) -> None:
        self._retrieval = SemanticRetrievalService(model_router=model_router)

    async def retrieve(
        self,
        db: AsyncSession,
        user_id: uuid.UUID,
        query: str,
        decision: PlannerDecision,
    ) -> list[DocumentEvidence]:
        """
        Executes the retrieval plan and returns deduplicated `DocumentEvidence` objects.

        Args:
            db:       Active async database session.
            user_id:  Owner identity used to scope the retrieval.
            query:    The original user query (used for embedding generation).
            decision: Structured plan from the document analysis planner.

        Returns:
            List of document evidence sections, capped at `decision.max_sections`.
        """
        cap = decision.max_sections
        collected: list[DocumentEvidence] = []
        seen: set[tuple[str, str]] = set()  # (section_text, document_source)

        document_scope = decision.priority_documents or [None]  # type: ignore[list-item]
        section_scope = decision.target_sections or [None]  # type: ignore[list-item]

        for doc_id in document_scope:
            for section_type in section_scope:
                if len(collected) >= cap:
                    break

                remaining = cap - len(collected)
                sections = await self._retrieval.retrieve(
                    db=db,
                    user_id=user_id,
                    query=query,
                    top_k=remaining,
                    document_id=doc_id,  # None → no document filter
                    section_type=section_type,  # None → no section filter
                )

                for section in sections:
                    identity = (section.section_text, section.document_source)
                    if identity in seen:
                        continue
                    seen.add(identity)
                    collected.append(
                        DocumentEvidence(
                            section_text=section.section_text,
                            section_type=section.section_type,
                            document_source=section.document_source,
                            similarity_score=section.similarity_score,
                        )
                    )
                    if len(collected) >= cap:
                        break

        logger.debug(
            "retrieval_strategy_complete",
            total_retrieved=len(collected),
            cap=cap,
            user_id=str(user_id),
        )
        return collected
