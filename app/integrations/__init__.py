from functools import lru_cache

from app.integrations.model_router import ModelRouter


@lru_cache
def get_model_router() -> ModelRouter:
    """Returns a cached singleton instance of the ModelRouter."""
    return ModelRouter()
