from typing import Any

from app.schemas.research import CitedSource, QualityReport


class QualityGuardService:
    """
    Pure logic barrier defending against hallucinated sub-sections, weak sources,
    and poor quality final assemblies before LLM Refinement.
    """

    MIN_SECTION_WORD_COUNT = 30

    @classmethod
    def check(
        cls,
        sources: list[CitedSource],
        report_data: dict[str, Any],
        removed_duplicates: int
    ) -> QualityReport:
        """
        Generates deterministic quality metrics. (Takes dict to avoid circular deps during assembly).
        """
        weak_sources = [s.url for s in sources if s.confidence_tag == "low"]

        unsupported_sections: list[str] = []

        # Guard text fields
        text_fields = {
            "abstract": report_data.get("abstract", ""),
            "research_summary": report_data.get("research_summary", ""),
            "comparative_analysis": report_data.get("comparative_analysis", "")
        }

        for name, text in text_fields.items():
            words = text.split() if text else []
            if len(words) < cls.MIN_SECTION_WORD_COUNT:
                unsupported_sections.append(name)

        # Calculate a pure deterministic quality scalar [0.0 - 1.0]
        total_sources = len(sources) if sources else 1
        high_source_ratio = len([s for s in sources if s.confidence_tag == "high"]) / total_sources

        total_tracked_sections = len(text_fields)
        valid_sections_ratio = (total_tracked_sections - len(unsupported_sections)) / total_tracked_sections

        raw_score = high_source_ratio * valid_sections_ratio

        # Clamp bounds
        quality_score = max(0.0, min(1.0, float(raw_score)))

        return QualityReport(
            weak_sources=weak_sources,
            removed_duplicates=removed_duplicates,
            unsupported_sections=unsupported_sections,
            quality_score=quality_score
        )
