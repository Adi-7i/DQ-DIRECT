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
