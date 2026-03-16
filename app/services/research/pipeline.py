import structlog
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings
from app.integrations.model_router import ModelRouter
from app.models.report import Report
from app.models.research_query import ResearchQuery
from app.models.research_source import ResearchSource
from app.schemas.research import PlannerOutput, ResearchQueryRequest, ResearchReport

from .context_builder import ContextBuilderService
from .embedding import EmbeddingService

# Phase 2 component imports
from .planner import QueryPlannerService
from .reasoning import ReasoningService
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

    async def _update_status(self, query: ResearchQuery, status: str) -> None:
        """Utility for pushing state-machine step increments to the database safely."""
        query.status = status
        await self.db.commit()

    async def execute(
        self,
        request: ResearchQueryRequest,
        query_record: ResearchQuery
    ) -> tuple[ResearchReport, PlannerOutput]:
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

            # DB Finalization
            db_report = Report(
                user_id=query_record.user_id,
                research_query_id=query_record.id,
                title=f"Research on: {request.query[:100]}",
                content=report.model_dump_json(indent=2),
                format="JSON"
            )
            self.db.add(db_report)

            query_record.result_summary = report.summary
            await self._update_status(query_record, "COMPLETED")

            return report, plan

        except Exception as e:
            logger.error("pipeline_failed", query_id=str(query_record.id), error=str(e))
            query_record.result_summary = f"Pipeline execution failed: {str(e)}"
            await self._update_status(query_record, "FAILED")
            raise e
