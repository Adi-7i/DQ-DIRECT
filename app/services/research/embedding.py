import structlog

from app.core.config import Settings
from app.integrations.model_router import ModelRouter
from app.schemas.research import AnalyzedSource, EmbeddedSource

logger = structlog.get_logger()

class EmbeddingService:
    """Uses text-embedding-3-small to embed filtered source content."""

    def __init__(self, settings: Settings, model_router: ModelRouter) -> None:
        self.settings = settings
        self.model_router = model_router
        self.deployment = settings.AZURE_DEPLOYMENT_EMBEDDING

    async def embed_sources(self, sources: list[AnalyzedSource]) -> list[EmbeddedSource]:
        """
        Embeds the title and snippet of each strongly relevant source.
        Gracefully handles individual embedding failures by skipping them.
        """
        embedded = []
        for s in sources:
            text_to_embed = f"{s.title}\n{s.snippet}"
            try:
                vector = await self.model_router.embed(text=text_to_embed, deployment=self.deployment)
                embedded.append(EmbeddedSource(
                    **s.model_dump(),
                    embedding=vector
                ))
            except Exception as e:
                logger.warning("embedding_failed_for_source", url=s.url, error=str(e))
                continue

        return embedded
