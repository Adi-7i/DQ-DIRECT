from typing import Any, Generic, TypeVar

from pydantic import BaseModel, Field

T = TypeVar("T")


class SuccessResponse(BaseModel, Generic[T]):
    """Standard success envelope for single item responses."""
    success: bool = True
    data: T
    request_id: str | None = None


class ErrorDetail(BaseModel):
    """Specific details about an error (e.g., validation arrays)."""
    code: str
    message: str
    details: Any | None = None


class ErrorResponse(BaseModel):
    """Standard error payload returned by exception handlers."""
    success: bool = False
    error: ErrorDetail
    request_id: str | None = None


class PaginationParams(BaseModel):
    """Standard parameters for offset-based pagination."""
    limit: int = Field(default=20, ge=1, le=100)
    offset: int = Field(default=0, ge=0)


class PaginatedResponse(BaseModel, Generic[T]):
    """Standard success envelope for multiple paginated items."""
    success: bool = True
    data: list[T]
    total: int
    limit: int
    offset: int
    request_id: str | None = None
