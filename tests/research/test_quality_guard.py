from app.schemas.research import CitedSource
from app.services.research.quality_guard import QualityGuardService


def test_quality_guard_detects_weak_sources() -> None:
    """Verify weak source detection works using the confidence tag payload constraint."""
    sources = [
        CitedSource(url="http://a.com", title="A", snippet="1", relevance_score=0.9, citation_key=1, confidence_tag="high", formatted_citation=""),
        CitedSource(url="http://b.com", title="B", snippet="2", relevance_score=0.2, citation_key=2, confidence_tag="low", formatted_citation=""),
    ]

    report_data = {
        "abstract": "word " * 40,
        "research_summary": "word " * 40,
        "comparative_analysis": "word " * 40,
    }

    quality = QualityGuardService.check(sources, report_data, removed_duplicates=0)

    assert "http://b.com" in quality.weak_sources
    assert len(quality.unsupported_sections) == 0

def test_quality_guard_detects_short_sections() -> None:
    """Verify Quality Guard dynamically flags sections below minimum word limits."""
    sources = [
        CitedSource(url="http://a.com", title="A", snippet="1", relevance_score=0.9, citation_key=1, confidence_tag="high", formatted_citation=""),
    ]

    report_data = {
        "abstract": "word " * 40,
        "research_summary": "too short", # Will trigger unsupported rule
        "comparative_analysis": "word " * 40,
    }

    quality = QualityGuardService.check(sources, report_data, removed_duplicates=0)

    assert "research_summary" in quality.unsupported_sections

def test_quality_score_calculation() -> None:
    """Verify quality score ratios calculate safely."""
    sources = [
        CitedSource(url="http://a.com", title="A", snippet="1", relevance_score=0.9, citation_key=1, confidence_tag="high", formatted_citation=""),
        CitedSource(url="http://b.com", title="B", snippet="2", relevance_score=0.2, citation_key=2, confidence_tag="low", formatted_citation=""),
    ]

    report_data = {
        "abstract": "word " * 40,
        "research_summary": "word " * 40,
        "comparative_analysis": "word " * 40,
    }

    quality = QualityGuardService.check(sources, report_data, removed_duplicates=0)

    # high ratio: 1/2 = 0.5
    # section ratio: 3/3 = 1.0
    # Final score = 0.5
    assert quality.quality_score == 0.5
