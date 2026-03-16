import uuid
from typing import Any

from fastapi import APIRouter, Depends
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings, get_settings
from app.core.security import get_current_user_stub
from app.db.session import get_db
from app.integrations import get_model_router
from app.integrations.model_router import ModelRouter
from app.schemas.document_analysis import DocumentAnalysisContext, DocumentAnalysisRequest
from app.schemas.research_report import GenerateReportRequest, ResearchIntelligenceResult
from app.services.documents.analysis.pipeline import DocumentAnalysisPipeline
from app.services.documents.analysis.research_report_service import ResearchReportService

router = APIRouter()


@router.post("/analyze-context", response_model=DocumentAnalysisContext)
async def analyze_document_context(
    request: DocumentAnalysisRequest,
    db: AsyncSession = Depends(get_db),
    user_id_str: str = Depends(get_current_user_stub),
    settings: Settings = Depends(get_settings),
    model_router: ModelRouter = Depends(get_model_router),
) -> Any:
    """
    Phase 4 Step 3: Document Intelligence Context Generation.
    Executes the 5-stage planner / retrieval pipeline to build a reasoning-ready context.
    """
    user_id = uuid.UUID(user_id_str)
    pipeline = DocumentAnalysisPipeline(db=db, settings=settings, model_router=model_router)
    return await pipeline.execute(request, user_id=user_id)


@router.post("/generate-report", response_model=ResearchIntelligenceResult)
async def generate_research_report(
    request: GenerateReportRequest,
    user_id_str: str = Depends(get_current_user_stub),
    model_router: ModelRouter = Depends(get_model_router),
) -> Any:
    """
    Phase 4 Step 4: Final Research Intelligence Generation.
    Consumes a DocumentAnalysisContext and outputs a final structured academic report
    with deep mathematical reasoning and optional diagram rendering decisions.
    """
    orchestrator = ResearchReportService(model_router=model_router)
    return await orchestrator.execute(context=request.context, query=request.query)
