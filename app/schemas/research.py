import uuid

from pydantic import BaseModel, ConfigDict, Field


class ResearchQueryRequest(BaseModel):
    """Payload for submitting a new research query."""
    query: str = Field(..., description="The natural language research question or topic.")
    language: str | None = Field("en", description="Optional language hint for the planner.")
    depth: str | None = Field("comprehensive", description="Desired depth of research (e.g. quick, comprehensive).")


class PlannerOutput(BaseModel):
    """Structured output from the GPT-OSS-120B Query Planner."""
    intent: str = Field(..., description="The detected overarching intent of the user's query.")
    subqueries: list[str] = Field(..., description="List of highly specific search queries to execute against SearchXNG.")
    search_plan: str = Field(..., description="High-level analytical plan for connecting findings.")


class SearchResult(BaseModel):
    """A normalized search result retrieved from SearchXNG."""
    url: str
    title: str
    snippet: str
    source: str | None = None


class AnalyzedSource(SearchResult):
    """A search result scored for relevance by DeepSeek."""
    relevance_score: float = Field(..., ge=0.0, le=1.0)


class EmbeddedSource(AnalyzedSource):
    """An analyzed source enriched with text-embedding-3-small vector."""
    embedding: list[float]


class ReasoningOutput(BaseModel):
    """Structured deduction output from DeepSeek R1-0528."""
    contradictions: list[str] = Field(default_factory=list, description="Any opposing claims found between sources.")
    trends: list[str] = Field(default_factory=list, description="Emerging patterns detected in the context.")
    inferences: list[str] = Field(default_factory=list, description="Logical deductions not explicitly stated in sources.")
    analytical_summary: str = Field(..., description="A synthesis of the reasoning process.")


class ResearchReport(BaseModel):
    """The final research synthesis output from GPT-4.1."""
    summary: str = Field(..., description="High-level answer to the user's overarching query.")
    key_findings: list[str] = Field(..., description="Core factual takeaways.")
    comparative_analysis: str = Field(..., description="Different viewpoints or statistics compared against each other.")
    sources: list[str] = Field(..., description="List of URLs used to compile the final report.")


class ResearchQueryResponse(BaseModel):
    """Outer API response wrapping the final report and metadata."""
    query_id: uuid.UUID
    status: str
    report: ResearchReport | None = None
    planner_metadata: PlannerOutput | None = None

    model_config = ConfigDict(from_attributes=True)


class CitedSource(AnalyzedSource):
    """An analyzed source enriched with confidence tagging and APA citation metadata."""
    citation_key: int
    confidence_tag: str = Field(..., description="'high', 'medium', or 'low'")
    formatted_citation: str = Field(..., description="APA styled inline citation string")


class QualityReport(BaseModel):
    """Metadata regarding the automated quality checks run prior to structuring."""
    weak_sources: list[str] = Field(default_factory=list, description="URLs marked as low confidence.")
    removed_duplicates: int = Field(0, description="Count of sources stripped during deduplication.")
    unsupported_sections: list[str] = Field(default_factory=list, description="Names of generated sections failing word count requirements.")
    quality_score: float = Field(..., ge=0.0, le=1.0, description="Overall robustness metric.")


class LongFormReport(BaseModel):
    """The fully structured academic research report."""
    title: str = Field(..., description="Generated title.")
    abstract: str = Field(..., description="Short summary of the report.")
    research_summary: str = Field(..., description="Comprehensive answer to the query.")
    key_findings: list[str] = Field(..., description="Core actionable takeaways.")
    comparative_analysis: str = Field(..., description="Analysis of contradictions and trends.")
    limitations: list[str] = Field(..., description="Methodological boundaries based on reasoning contradictions.")
    future_directions: list[str] = Field(..., description="Open questions based on reasoning trends.")
    references: list[CitedSource] = Field(..., description="List of cited sources.")


class ExportMetadata(BaseModel):
    """Details regarding the downloadable artifact."""
    pdf_available: bool
    pdf_path: str | None = None
    generated_at: str  # ISO string


class ResearchQueryResponseV3(ResearchQueryResponse):
    """The upgraded V3 response payload including quality checks and the long-form report."""
    long_form_report: LongFormReport | None = None
    quality_report: QualityReport | None = None
    citations: list[CitedSource] | None = None
    export_metadata: ExportMetadata | None = None
