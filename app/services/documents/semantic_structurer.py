import re
from collections import defaultdict

from app.services.documents.types import ParsedTextBlock, SemanticSectionData


class SemanticStructurerService:
    """
    Builds deterministic semantic sections from parsed document blocks.
    """

    SECTION_SEQUENCE = (
        "Abstract",
        "Introduction",
        "Methodology",
        "Results",
        "Conclusion",
        "References",
    )

    _HEADING_ALIASES = {
        "Abstract": {"abstract", "executive summary", "summary"},
        "Introduction": {"background", "introduction", "overview"},
        "Methodology": {"materials and methods", "method", "methodology", "methods"},
        "Results": {"analysis", "findings", "results", "results and discussion"},
        "Conclusion": {"conclusion", "conclusions", "discussion", "discussion and conclusion"},
        "References": {"bibliography", "references", "works cited"},
    }

    _REFERENCE_LINE_PATTERN = re.compile(
        r"^\s*(\[\d+\]|doi:|https?://|[A-Z][a-z]+,\s+[A-Z]\.)",
        re.IGNORECASE,
    )
    _HEADING_PREFIX_PATTERN = re.compile(r"^\s*([ivxlcdm]+|\d+(\.\d+)*|[a-z])[\)\.\-:\s]+", re.IGNORECASE)

    def structure(self, text_blocks: list[ParsedTextBlock]) -> list[SemanticSectionData]:
        blocks = [block for block in text_blocks if block.text.strip()]
        if not blocks:
            return []

        heading_detected = False
        section_buffers: dict[str, list[str]] = defaultdict(list)
        section_pages: dict[str, int | None] = dict.fromkeys(self.SECTION_SEQUENCE, None)
        current_section: str | None = None

        for block in blocks:
            section_candidate = self._match_section_heading(block.text, require_explicit=block.is_heading)
            if section_candidate is not None:
                heading_detected = True
                current_section = section_candidate
                if section_pages[current_section] is None:
                    section_pages[current_section] = block.page_reference
                continue

            if current_section is None:
                current_section = "Abstract" if not section_buffers["Abstract"] else "Introduction"
                if section_pages[current_section] is None:
                    section_pages[current_section] = block.page_reference

            if section_pages[current_section] is None:
                section_pages[current_section] = block.page_reference
            section_buffers[current_section].append(block.text.strip())

        if not heading_detected:
            return self._fallback_structure(blocks)

        return self._to_semantic_sections(section_buffers, section_pages)

    def _fallback_structure(self, blocks: list[ParsedTextBlock]) -> list[SemanticSectionData]:
        section_buffers: dict[str, list[str]] = defaultdict(list)
        section_pages: dict[str, int | None] = dict.fromkeys(self.SECTION_SEQUENCE, None)

        thresholds = (
            (0.10, "Abstract"),
            (0.35, "Introduction"),
            (0.60, "Methodology"),
            (0.82, "Results"),
            (0.93, "Conclusion"),
            (1.00, "References"),
        )

        total = len(blocks)
        for index, block in enumerate(blocks):
            ratio = (index + 1) / total
            if self._looks_like_reference(block.text):
                section = "References"
            else:
                section = "References"
                for threshold, candidate in thresholds:
                    if ratio <= threshold:
                        section = candidate
                        break
            if section_pages[section] is None:
                section_pages[section] = block.page_reference
            section_buffers[section].append(block.text.strip())

        return self._to_semantic_sections(section_buffers, section_pages)

    def _to_semantic_sections(
        self,
        section_buffers: dict[str, list[str]],
        section_pages: dict[str, int | None],
    ) -> list[SemanticSectionData]:
        sections: list[SemanticSectionData] = []
        order = 1
        for section_name in self.SECTION_SEQUENCE:
            lines = [line for line in section_buffers[section_name] if line]
            if not lines:
                continue
            sections.append(
                SemanticSectionData(
                    section_type=section_name,
                    section_order=order,
                    page_reference=section_pages[section_name],
                    raw_text="\n\n".join(lines),
                )
            )
            order += 1
        return sections

    def _match_section_heading(self, text: str, require_explicit: bool) -> str | None:
        normalized = self._normalize_heading(text)
        if not normalized:
            return None
        for section_name, aliases in self._HEADING_ALIASES.items():
            if normalized in aliases:
                return section_name
        if require_explicit:
            return None
        if len(normalized.split()) > 5:
            return None
        for section_name, aliases in self._HEADING_ALIASES.items():
            if any(alias in normalized for alias in aliases):
                return section_name
        return None

    def _normalize_heading(self, text: str) -> str:
        lowered = text.lower().strip()
        lowered = self._HEADING_PREFIX_PATTERN.sub("", lowered)
        lowered = re.sub(r"[^a-z0-9\s&]", " ", lowered)
        lowered = re.sub(r"\s+(and|&)\s+", " and ", lowered)
        lowered = re.sub(r"[:\-]+$", "", lowered)
        lowered = " ".join(lowered.split())
        return lowered

    def _looks_like_reference(self, text: str) -> bool:
        sample = text.strip()
        if not sample:
            return False
        return bool(self._REFERENCE_LINE_PATTERN.match(sample))
