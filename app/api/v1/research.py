import uuid
from typing import Any

from fastapi import APIRouter, Depends
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings, get_settings
from app.core.security import get_current_user_stub
from app.db.session import get_db
from app.integrations import get_model_router
from app.integrations.model_router import ModelRouter
from app.models.research_query import ResearchQuery
from app.schemas.research import ResearchQueryRequest, ResearchQueryResponse
from app.services.research.pipeline import ResearchPipeline

router = APIRouter()

@router.post("/query", response_model=ResearchQueryResponse)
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
        report, planner_metadata = await pipeline.execute(request, query_record)
        return ResearchQueryResponse(
            query_id=query_record.id,
            status=query_record.status,
            report=report,
            planner_metadata=planner_metadata
        )
    except Exception as e:
        # FastAPIs global exception handler maps AppError down to 502/500 JSON envelopes
        raise e
