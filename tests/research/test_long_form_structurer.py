from app.schemas.research import CitedSource, ReasoningOutput, ResearchReport
from app.services.research.long_form_structurer import LongFormStructurerService


def test_long_form_structurer_building() -> None:
    """Verify deterministic extraction formats the Academic Schema properly."""

    report = ResearchReport(
        summary="Sentence one. Sentence two. Sentence three. Sentence four.",
        key_findings=["Finding 1"],
        comparative_analysis="Analysis content.",
        sources=["http://a.com"]
    )

    reasoning = ReasoningOutput(
        contradictions=["Methodological gap 1"],
        trends=["Future trajectory 1"],
        inferences=[],
        analytical_summary="..."
    )

    citations = [
        CitedSource(url="http://a.com", title="A", snippet="1", relevance_score=0.9, citation_key=1, confidence_tag="high", formatted_citation="[1] A")
    ]

    original_query = "What is quantum computing?! @#$"

    long_form = LongFormStructurerService.build(report, reasoning, citations, original_query)

    assert long_form.title == "What Is Quantum Computing"
    assert long_form.abstract == "Sentence one. Sentence two. Sentence three."
    assert long_form.limitations[0] == "Methodological gap 1"
    assert long_form.future_directions[0] == "Future trajectory 1"
    assert long_form.references[0].citation_key == 1
