from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

from app.schemas.common import SuccessResponse


class ComponentHealth(BaseModel):
    """Health status of an individual backend component."""
    status: Literal["ok", "degraded", "down"]
    message: str | None = None
    latency_ms: float | None = None


class HealthStatus(BaseModel):
    """Overall application health snapshot."""
    status: Literal["ok", "degraded", "down"]
    version: str = Field(description="API semantic version")
    timestamp: datetime = Field(description="UTC timestamp of the check")
    components: dict[str, ComponentHealth]


# The full response wrapper for GET /health
class HealthResponse(SuccessResponse[HealthStatus]):
    pass
