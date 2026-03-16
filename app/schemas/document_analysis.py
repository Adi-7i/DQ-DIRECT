"""
Pydantic schemas for the Phase 4 Step 3 Document Intelligence pipeline.

These types flow through the semi-agentic investigation layer:
  DocumentAnalysisRequest → PlannerDecision → DocumentEvidence+
  → SufficiencyVerdict → WebEvidence* → DocumentAnalysisContext
"""

from __future__ import annotations

import uuid
from typing import Literal

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Inbound Request
# ---------------------------------------------------------------------------


class DocumentAnalysisRequest(BaseModel):
    """Inbound payload for the document intelligence pipeline."""

    query: str = Field(..., min_length=1, description="User's natural-language analysis question.")
    document_ids: list[uuid.UUID] = Field(
        default_factory=list,
        description="Optional set of document IDs to constrain retrieval. "
                    "Empty means search across all user documents.",
    )
    max_sections: int = Field(
        default=10,
        ge=1,
        le=50,
        description="Hard cap on total retrieved sections, overridable by the planner.",
    )


# ---------------------------------------------------------------------------
# Planner Output
# ---------------------------------------------------------------------------


AnalysisMode = Literal[
    "single_document",
    "cross_document_compare",
    "deep_section_analysis",
    "general_overview",
]


class PlannerDecision(BaseModel):
    """Structured output produced by the document analysis planner (GPT-OSS-120B)."""

    analysis_mode: AnalysisMode = Field(
        ..., description="How the query should be investigated across documents."
    )
    target_sections: list[str] = Field(
        default_factory=list,
        description="Semantic section types to prioritise (e.g. 'methodology', 'results').",
    )
    web_search_allowed: bool = Field(
        ..., description="Whether the planner permits a web evidence fallback."
    )
    max_sections: int = Field(
        ..., ge=1, le=50, description="Retrieval depth decided by the planner."
    )
    priority_documents: list[uuid.UUID] = Field(
        default_factory=list,
        description="Specific document IDs the planner wants to search first. "
                    "Empty means no priority override.",
    )


# ---------------------------------------------------------------------------
# Retrieval Output
# ---------------------------------------------------------------------------


class DocumentEvidence(BaseModel):
    """A single semantically retrieved document section with provenance metadata."""

    section_text: str = Field(..., description="Raw section content.")
    section_type: str = Field(..., description="Semantic label (e.g. 'methodology').")
    document_source: str = Field(..., description="Filename of the originating document.")
    similarity_score: float = Field(..., ge=0.0, le=1.0)


# ---------------------------------------------------------------------------
# Sufficiency Verdict
# ---------------------------------------------------------------------------


class SufficiencyVerdict(BaseModel):
    """Output from the evidence sufficiency evaluator (DeepSeek-V3.1)."""

    sufficient: bool = Field(
        ..., description="True when retrieved evidence can adequately answer the query."
    )
    needs_web: bool = Field(
        ..., description="True when document evidence alone is weak and web sources would add value."
    )
    reason: str = Field(..., description="Short natural-language explanation of the verdict.")


# ---------------------------------------------------------------------------
# Web Evidence
# ---------------------------------------------------------------------------


class WebEvidence(BaseModel):
    """A single scored web source retrieved via SearchXNG and filtered by DeepSeek."""

    url: str
    title: str
    snippet: str
    source: str | None = None
    relevance_score: float = Field(..., ge=0.0, le=1.0)


# ---------------------------------------------------------------------------
# Final Pipeline Output
# ---------------------------------------------------------------------------


class DocumentAnalysisContext(BaseModel):
    """
    Final structured context object produced by the document intelligence pipeline.

    This is the handoff artifact for downstream reasoning (Phase 4 Step 4+).
    It contains all evidence, decisions, and a merged reasoning-ready context string.
    """

    planner_decision: PlannerDecision
    document_evidence: list[DocumentEvidence] = Field(default_factory=list)
    web_evidence: list[WebEvidence] = Field(default_factory=list)
    merged_context: str = Field(
        ..., description="Reasoning-ready merged context prepared by the evidence merge layer."
    )
    confidence: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Overall confidence estimate for the assembled context (0.0–1.0).",
    )
