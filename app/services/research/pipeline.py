import structlog
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings
from app.integrations.model_router import ModelRouter
from app.models.research_query import ResearchQuery
from app.models.research_source import ResearchSource
from app.schemas.research import (
    ExportMetadata,
    LongFormReport,
    PlannerOutput,
    QualityReport,
    ResearchQueryRequest,
)

# Phase 3 component imports
from .citation import CitationService
from .context_builder import ContextBuilderService
from .embedding import EmbeddingService
from .long_form_structurer import LongFormStructurerService
from .memory import ResearchMemoryService
from .pdf_export import PDFExportService

# Phase 2 component imports
from .planner import QueryPlannerService
from .quality_guard import QualityGuardService
from .reasoning import ReasoningService
from .report_refinement import ReportRefinementService
from .searchxng import SearchXNGService
from .synthesis import SynthesisService
from .webpage_analysis import WebpageAnalysisService

logger = structlog.get_logger()

class ResearchPipeline:
    """
    Orchestrator for the Deep Research multi-model architecture.
    Handles DB mutation transitions across the 7 pipeline stages.
    """

    def __init__(self, db: AsyncSession, settings: Settings, model_router: ModelRouter) -> None:
        self.db = db
        # Instantiating the pipeline services
        self.planner = QueryPlannerService(settings, model_router)
        self.searchxng = SearchXNGService(settings)
        self.analyzer = WebpageAnalysisService(settings, model_router)
        self.embedder = EmbeddingService(settings, model_router)
        self.context_builder = ContextBuilderService(settings, model_router)
        self.reasoner = ReasoningService(settings, model_router)
        self.synthesizer = SynthesisService(settings, model_router)
        # Phase 3 stateful instance services
        self.refiner = ReportRefinementService(settings, model_router)
        self.pdf_exporter = PDFExportService(settings)

    async def _update_status(self, query: ResearchQuery, status: str) -> None:
        """Utility for pushing state-machine step increments to the database safely."""
        query.status = status
        await self.db.commit()

    async def execute(
        self,
        request: ResearchQueryRequest,
        query_record: ResearchQuery
    ) -> tuple[LongFormReport, PlannerOutput, QualityReport, ExportMetadata]:
        """
        Executes the Phase 2 research pipeline exactly as defined in the target architecture.
        """
        try:
            # Stage 1. Planning (GPT-OSS-120B)
            await self._update_status(query_record, "PLANNING")
            plan = await self.planner.plan(request)
            query_record.parameters = plan.model_dump()
            await self.db.commit()

            # Stage 2. Searching (SearchXNG)
            await self._update_status(query_record, "SEARCHING")
            raw_sources = await self.searchxng.search(plan.subqueries)

            # Stage 3. Analyzing (DeepSeek V3.1)
            await self._update_status(query_record, "ANALYZING")
            analyzed = await self.analyzer.analyze(raw_sources)

            # Stage 4. Embedding (text-embedding-3-small)
            # Embeddings happen contextually inside processing
            embedded = await self.embedder.embed_sources(analyzed)

            # DB Persist
            for source in embedded:
                db_source = ResearchSource(
                    research_query_id=query_record.id,
                    url=source.url,
                    title=source.title,
                    snippet=source.snippet,
                    relevance_score=source.relevance_score,
                    embedding=source.embedding
                )
                self.db.add(db_source)
            await self.db.commit()

            # Stage 5. Context Building (DeepSeek V3.1)
            await self._update_status(query_record, "BUILDING_CONTEXT")
            context = await self.context_builder.build(embedded, plan)

            # Stage 6. Reasoning (DeepSeek R1-0528)
            await self._update_status(query_record, "REASONING")
            reasoning_out = await self.reasoner.reason(context, request.query)

            # Stage 7. Synthesis (GPT-4.1)
            await self._update_status(query_record, "SYNTHESIZING")
            report = await self.synthesizer.synthesize(reasoning_out, analyzed, request.query)

            # ----- PHASE 3 QUALITY PERFECTION LAYER ----- #

            # Stage 8. Citation Formatting (Sync logic)
            await self._update_status(query_record, "CITING")
            citations, duplicates_count = CitationService.build(analyzed)

            # Stage 9. Long-Form Academic Structuring (Sync logic)
            await self._update_status(query_record, "STRUCTURING")
            long_form = LongFormStructurerService.build(report, reasoning_out, citations, request.query)

            # Stage 10. Quality Guard Validation (Sync logic)
            await self._update_status(query_record, "QUALITY_CHECK")
            quality = QualityGuardService.check(citations, long_form.model_dump(), duplicates_count)

            # Stage 11. LLM Polish Refinement (Async logic via GPT-4.1)
            await self._update_status(query_record, "REFINING")
            polished_long_form = await self.refiner.refine(long_form)

            # Stage 12. PDF Report Generation (Sync logic)
            await self._update_status(query_record, "EXPORTING")
            from datetime import datetime
            pdf_path = self.pdf_exporter.generate(polished_long_form, query_record.id)
            export_metadata = ExportMetadata(
                pdf_available=pdf_path is not None,
                pdf_path=pdf_path,
                generated_at=datetime.utcnow().isoformat() + "Z"
            )

            # Stage 13. Deep Memory Integration (Async DB injection)
            await ResearchMemoryService.persist(
                self.db, query_record, polished_long_form, quality, export_metadata
            )

            # Override standard Phase 2 completion string
            query_record.result_summary = polished_long_form.abstract
            await self._update_status(query_record, "COMPLETED")

            return polished_long_form, plan, quality, export_metadata

        except Exception as e:
            logger.error("pipeline_failed", query_id=str(query_record.id), error=str(e))
            query_record.result_summary = f"Pipeline execution failed: {str(e)}"
            await self._update_status(query_record, "FAILED")
            raise e
