import uuid
from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings, get_settings
from app.core.security import get_current_user_stub
from app.db.session import get_db
from app.integrations import get_model_router
from app.integrations.model_router import ModelRouter
from app.models.research_query import ResearchQuery
from app.schemas.research import ResearchQueryRequest, ResearchQueryResponseV3
from app.services.research.pipeline import ResearchPipeline

router = APIRouter()

@router.post("/query", response_model=ResearchQueryResponseV3)
async def create_research_query(
    request: ResearchQueryRequest,
    db: AsyncSession = Depends(get_db),
    user_id_str: str = Depends(get_current_user_stub),
    settings: Settings = Depends(get_settings),
    model_router: ModelRouter = Depends(get_model_router),
) -> Any:
    """
    Submits a new deep research query.
    Executes the multi-model architecture across 7 stages to synthesize an enterprise report.
    """
    # Create the initial row to anchor the pipeline
    user_id = uuid.UUID(user_id_str)

    query_record = ResearchQuery(
        user_id=user_id,
        query_text=request.query,
        status="PENDING"
    )
    db.add(query_record)
    await db.commit()
    await db.refresh(query_record)

    pipeline = ResearchPipeline(db=db, settings=settings, model_router=model_router)

    try:
        report, planner_metadata, quality, export = await pipeline.execute(request, query_record)
        return ResearchQueryResponseV3(
            query_id=query_record.id,
            status=query_record.status,
            long_form_report=report,
            planner_metadata=planner_metadata,
            quality_report=quality,
            citations=report.references,
            export_metadata=export
        )
    except Exception as e:
        # FastAPIs global exception handler maps AppError down to 502/500 JSON envelopes
        raise e

@router.get("/{query_id}/export")
async def export_research_pdf(
    query_id: uuid.UUID,
    db: AsyncSession = Depends(get_db),
    user_id_str: str = Depends(get_current_user_stub)
) -> FileResponse:
    """
    Retrieves the generated offline PDF document mapped to the underlying ResearchQuery.
    """
    user_id = uuid.UUID(user_id_str)

    # Secure row lookup
    stmt = select(ResearchQuery).where(
        ResearchQuery.id == query_id,
        ResearchQuery.user_id == user_id
    )
    result = await db.execute(stmt)
    query_record = result.scalars().first()

    if not query_record:
        raise HTTPException(status_code=404, detail="Research payload not found or unauthorized.")

    export_meta = query_record.parameters.get("export_metadata", {}) if query_record.parameters else {}
    pdf_path = export_meta.get("pdf_path")

    if not pdf_path or not export_meta.get("pdf_available"):
        raise HTTPException(status_code=404, detail="PDF export not available for this record.")

    import os
    if not os.path.exists(pdf_path):
        raise HTTPException(status_code=404, detail="Artifact vanished from volume.")

    return FileResponse(
        path=pdf_path,
        filename=os.path.basename(pdf_path),
        media_type="application/pdf"
    )
