# Override default SSL context using certifi for wider cert authority support
import os
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

import certifi
import structlog
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.router import api_router
from app.core.config import get_settings
from app.core.exceptions import AppError, app_error_handler, global_exception_handler
from app.core.logging import setup_logging
from app.core.middleware import (
    RequestIDMiddleware,
    RequestTimingMiddleware,
    SecureHeadersMiddleware,
)
from app.db.session import engine

os.environ["SSL_CERT_FILE"] = certifi.where()

logger = structlog.get_logger()

@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """
    Handle initialization and teardown of external resources.
    """
    logger.info("application_startup", environment=get_settings().ENVIRONMENT)
    # E.g. connect to Redis, initialize ML models in future phases here
    yield
    # Cleanup DB connection pool
    logger.info("application_shutdown")
    await engine.dispose()

def create_application() -> FastAPI:
    """
    Factory to construct the FastAPI application with all middleware,
    routers, and exception handlers configured safely.
    """
    settings = get_settings()

    # Initialize structured logging globally
    setup_logging(log_level=settings.LOG_LEVEL)

    app = FastAPI(
        title=settings.PROJECT_NAME,
        version="1.0.0",
        openapi_url=f"{settings.API_V1_STR}/openapi.json",
        lifespan=lifespan,
        # Disable default exception handlers to enforce JSON consistency
        exception_handlers={
            AppError: app_error_handler,
            Exception: global_exception_handler,
        },
    )

    # Note: Middleware is executed bottom-up by Starlette.
    # Therefore, CORS should be added normally first so it wraps everything.
    # Then custom middleware is added, where the last added is the outermost wrapper.
    if settings.CORS_ORIGINS:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=settings.CORS_ORIGINS,
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
            expose_headers=["X-Request-ID"],
        )

    # 3. Innermost custom wrapper: Attach secure headers
    app.add_middleware(SecureHeadersMiddleware)
    # 2. Middle wrapper: Track elapsed time and emit request logs
    app.add_middleware(RequestTimingMiddleware)
    # 1. Outermost custom wrapper: Inject X-Request-ID into contextvars for all logs
    app.add_middleware(RequestIDMiddleware)

    # Mount the central versioned router
    app.include_router(api_router, prefix=settings.API_V1_STR)

    return app

# The Uvicorn entrypoint instance
app = create_application()
