import uuid
from typing import Any

from fastapi import Request
from fastapi.responses import JSONResponse
import structlog

logger = structlog.get_logger()


class DQBaseException(Exception):
    """Base exception for all application-level errors."""
    pass


class AppError(DQBaseException):
    """Generic application error with an HTTP status code and a predictable JSON payload."""

    def __init__(
        self,
        status_code: int,
        error_code: str,
        message: str,
        details: Any = None,
    ):
        self.status_code = status_code
        self.error_code = error_code
        self.message = message
        self.details = details
        super().__init__(message)


class NotFoundError(AppError):
    def __init__(self, message: str = "Resource not found", details: Any = None):
        super().__init__(404, "NOT_FOUND", message, details)


class ValidationError(AppError):
    def __init__(self, message: str = "Validation failed", details: Any = None):
        super().__init__(422, "VALIDATION_ERROR", message, details)


class UnauthorisedError(AppError):
    def __init__(self, message: str = "Not authenticated", details: Any = None):
        super().__init__(401, "UNAUTHORISED", message, details)


class ConflictError(AppError):
    def __init__(self, message: str = "Resource conflict", details: Any = None):
        super().__init__(409, "CONFLICT", message, details)


class InternalError(AppError):
    def __init__(self, message: str = "Internal server error", details: Any = None):
        super().__init__(500, "INTERNAL_ERROR", message, details)


async def app_error_handler(request: Request, exc: AppError) -> JSONResponse:
    """Handles domain-specific `AppError` exceptions, formatting them into standard responses."""
    request_id = request.headers.get("X-Request-ID")
    
    if exc.status_code >= 500:
        logger.error(
            "app_error",
            error_code=exc.error_code,
            message=exc.message,
            path=request.url.path,
            details=exc.details,
        )
    else:
        logger.warning(
            "app_error",
            error_code=exc.error_code,
            message=exc.message,
            path=request.url.path,
        )

    content: dict[str, Any] = {
        "success": False,
        "error": {
            "code": exc.error_code,
            "message": exc.message,
        },
        "request_id": request_id,
    }
    
    if exc.details:
        content["error"]["details"] = exc.details

    return JSONResponse(status_code=exc.status_code, content=content)


async def global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Catches unhandled exceptions to ensure the API still returns a consistent JSON envelope."""
    request_id = request.headers.get("X-Request-ID")
    
    logger.exception(
        "unhandled_exception",
        path=request.url.path,
        error=str(exc),
        error_class=exc.__class__.__name__,
    )

    return JSONResponse(
        status_code=500,
        content={
            "success": False,
            "error": {
                "code": "INTERNAL_ERROR",
                "message": "An unexpected error occurred.",
            },
            "request_id": request_id,
        },
    )
