from fastapi import APIRouter

from app.api.v1 import documents, health, research

api_router = APIRouter()

# Register all v1 endpoints
api_router.include_router(health.router, tags=["Health"])
# Future phases will add:
# api_router.include_router(auth.router, prefix="/auth", tags=["Auth"])
api_router.include_router(research.router, prefix="/research", tags=["Research"])
api_router.include_router(documents.router, prefix="/documents", tags=["Documents"])
