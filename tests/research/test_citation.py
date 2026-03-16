from app.schemas.research import AnalyzedSource
from app.services.research.citation import CitationService


def test_citation_deduplication() -> None:
    """Verify CitationService normalizes URLs and strips identical domains/paths cleanly."""
    sources = [
        AnalyzedSource(url="https://www.example.com/foo/", title="A", snippet="1", relevance_score=0.9),
        AnalyzedSource(url="https://example.com/foo", title="A", snippet="2", relevance_score=0.8),
        AnalyzedSource(url="http://example.com/foo?tracking=123", title="A", snippet="3", relevance_score=0.7),
        AnalyzedSource(url="https://other.com/bar", title="B", snippet="4", relevance_score=0.6)
    ]

    deduped = CitationService.deduplicate(sources)

    # Should resolve down to 2 unique documents ignoring tracking params and www limits
    assert len(deduped) == 2
    assert deduped[0].url == "https://www.example.com/foo/"
    assert deduped[1].url == "https://other.com/bar"

def test_citation_confidence_tags() -> None:
    """Verify CitationService assigns High, Medium, Low strict logic constraints based on confidence scoring."""
    sources = [
        AnalyzedSource(url="http://a.com", title="A", snippet="1", relevance_score=0.95),
        AnalyzedSource(url="http://b.com", title="B", snippet="2", relevance_score=0.55),
        AnalyzedSource(url="http://c.com", title="C", snippet="3", relevance_score=0.20),
    ]

    cited, removed = CitationService.build(sources)

    assert removed == 0
    assert len(cited) == 3
    assert cited[0].confidence_tag == "high"
    assert cited[1].confidence_tag == "medium"
    assert cited[2].confidence_tag == "low"

def test_citation_formatting() -> None:
    """Verify APA inline string generators format appropriately."""
    source = AnalyzedSource(url="https://example.com", title="The Science of Computing", snippet="1", relevance_score=0.9)
    cited, removed = CitationService.build([source])

    assert cited[0].formatted_citation == "[1] The Science of Computing. Retrieved from https://example.com"
