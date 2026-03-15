from datetime import datetime, timezone

import structlog
from fastapi import APIRouter

from app.db.session import check_db_connectivity
from app.schemas.health import ComponentHealth, HealthResponse, HealthStatus

logger = structlog.get_logger()
router = APIRouter()


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Application Health Check",
    description="Returns the status of the API and its core dependencies. Used by load balancers and orchestrators.",
)
async def health_check() -> HealthResponse:
    """Probes the application and database for readiness."""
    
    db_ok = await check_db_connectivity()
    
    # In future phases, Redis and Celery checks can be added here
    components = {
        "database": ComponentHealth(
            status="ok" if db_ok else "down",
            message="Connected" if db_ok else "Connection failed",
        )
    }
    
    overall_status = "ok" if db_ok else "degraded"
    
    if overall_status != "ok":
        logger.warning("health_check_degraded", components=components)
        
    status = HealthStatus(
        status=overall_status,
        version="1.0.0",  # Could be pulled from env or config
        timestamp=datetime.now(timezone.utc),
        components=components,
    )

    return HealthResponse(data=status)
