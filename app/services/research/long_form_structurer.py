import re

from app.schemas.research import CitedSource, LongFormReport, ReasoningOutput, ResearchReport


class LongFormStructurerService:
    """
    Deterministic assembly mapping raw analytical LLM outputs into a rigid academic report domain schema.
    No LLM inference takes place here.
    """

    @staticmethod
    def _generate_title(query: str) -> str:
        """Cleans and title-cases the query securely."""
        clean = re.sub(r'[^a-zA-Z0-9\s-]', '', query).strip()
        title = clean.title()
        if len(title) > 120:
            title = title[:117] + "..."
        return title

    @staticmethod
    def _generate_abstract(summary: str) -> str:
        """Extracts the first ~3 sentences of the main research summary."""
        sentences = re.split(r'(?<=[.!?]) +', summary.strip())
        return " ".join(sentences[:3])

    @classmethod
    def build(
        cls,
        report: ResearchReport,
        reasoning: ReasoningOutput,
        citations: list[CitedSource],
        original_query: str
    ) -> LongFormReport:
        """
        Maps disparate Phase 2 JSON boundaries cleanly into a LongFormReport payload.
        """
        title = cls._generate_title(original_query)
        abstract = cls._generate_abstract(report.summary)

        # Fallback frames if reasoning layer didn't deduce limitations/future directions
        limitations = reasoning.contradictions if reasoning.contradictions else ["No major methodological contradictions discovered in the source corpus."]
        future_directions = reasoning.trends if reasoning.trends else ["Future analysis should cross-reference a broader secondary timeframe."]

        return LongFormReport(
            title=title,
            abstract=abstract,
            research_summary=report.summary,
            key_findings=report.key_findings,
            comparative_analysis=report.comparative_analysis,
            limitations=limitations,
            future_directions=future_directions,
            references=citations
        )
