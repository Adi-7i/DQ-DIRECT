import structlog
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.report import Report
from app.models.research_query import ResearchQuery
from app.schemas.research import ExportMetadata, LongFormReport, QualityReport

logger = structlog.get_logger()

class ResearchMemoryService:
    """
    Handles robust persistence of the final complex Phase 3 state blocks deep into the PostgreSQL relations.
    """

    @staticmethod
    async def persist(
        db: AsyncSession,
        query_record: ResearchQuery,
        long_form: LongFormReport,
        quality: QualityReport,
        export: ExportMetadata
    ) -> None:
        """
        Atomically mutates the ResearchQuery and Report rows encapsulating all final findings.
        """
        try:
            # Upsert Quality & Export tracking cleanly into the query parameters dict
            if not query_record.parameters:
                query_record.parameters = {}

            query_record.parameters["quality_metadata"] = quality.model_dump()
            query_record.parameters["export_metadata"] = export.model_dump()

            # The LongFormReport schema replaces the Phase 2 simple JSON syntax entirely.
            db_report = Report(
                user_id=query_record.user_id,
                research_query_id=query_record.id,
                title=long_form.title,
                content=long_form.model_dump_json(indent=2),
                format="LONGFORM_JSON"
            )

            db.add(db_report)

            # The orchestrator will hit the final db.commit() boundary immediately after this returns

        except Exception as e:
            logger.error("memory_persistence_failed", error=str(e))
            raise e
