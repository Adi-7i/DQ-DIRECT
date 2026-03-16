from urllib.parse import urlparse

from app.schemas.research import AnalyzedSource, CitedSource


class CitationService:
    """
    Pure business logic for citation handling.
    Deduplicates URLs, tags confidence based on relevance, and formats APA-style inline citations.
    """

    @staticmethod
    def _normalize_url(url: str) -> str:
        """Strips query schemes, 'www.', and trailing slashes for identical domain checking."""
        parsed = urlparse(url)
        netloc = parsed.netloc.replace("www.", "")
        path = parsed.path.rstrip("/")
        normalized = f"{netloc}{path}".lower()
        return normalized

    @classmethod
    def deduplicate(cls, sources: list[AnalyzedSource]) -> list[AnalyzedSource]:
        """Removes any sources sharing the same normalized domain + path combination."""
        seen: set[str] = set()
        deduped: list[AnalyzedSource] = []

        for src in sources:
            norm_url = cls._normalize_url(src.url)
            # Use title as a secondary key if URL parsing yields ambiguous roots
            key = f"{norm_url}_{src.title.lower() if src.title else ''}"

            if key not in seen:
                seen.add(key)
                deduped.append(src)

        return deduped

    @staticmethod
    def tag_confidence(source: AnalyzedSource) -> str:
        """Determines academic confidence purely by the DeepSeek V3.1 relevance score."""
        if source.relevance_score >= 0.75:
            return "high"
        if source.relevance_score >= 0.50:
            return "medium"
        return "low"

    @staticmethod
    def format_citation(source: AnalyzedSource, index: int) -> str:
        """Produces a clean APA-style inline citation string."""
        title = source.title.strip() if source.title else "Unknown title"
        return f"[{index}] {title}. Retrieved from {source.url}"

    @classmethod
    def build(cls, sources: list[AnalyzedSource]) -> tuple[list[CitedSource], int]:
        """
        Runs deduplication -> confidence tagging -> citation formatting.
        Returns a tuple of (CitedSources, number_of_duplicates_removed).
        """
        original_count = len(sources)
        deduped = cls.deduplicate(sources)
        duplicates_removed = original_count - len(deduped)

        # Sort highest relevance first before indexing to enforce quality priority in citations
        sorted_sources = sorted(deduped, key=lambda s: s.relevance_score, reverse=True)

        cited_sources: list[CitedSource] = []
        for i, src in enumerate(sorted_sources, start=1):
            cited = CitedSource(
                **src.model_dump(),
                citation_key=i,
                confidence_tag=cls.tag_confidence(src),
                formatted_citation=cls.format_citation(src, i)
            )
            cited_sources.append(cited)

        return cited_sources, duplicates_removed
