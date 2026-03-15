from typing import Any

from openai import AsyncAzureOpenAI
import structlog

from app.core.config import get_settings
from app.core.exceptions import AppError

logger = structlog.get_logger()

class IntegrationError(AppError):
    """Raised when an external AI integration fails."""
    def __init__(self, message: str, details: Any = None):
        super().__init__(502, "INTEGRATION_ERROR", message, details)


class AzureAIClient:
    """
    Central wrapper around Azure OpenAI.
    Handles token limits, basic retries (via openai client), and standardises exceptions.
    """
    
    def __init__(self) -> None:
        settings = get_settings()
        # Initialize the underlying official async client
        self.client = AsyncAzureOpenAI(
            azure_endpoint=settings.AZURE_OPENAI_ENDPOINT,
            api_key=settings.AZURE_OPENAI_API_KEY,
            api_version=settings.AZURE_OPENAI_API_VERSION,
        )
        self.default_deployment = settings.AZURE_DEPLOYMENT_NAME

    async def chat(
        self, 
        messages: list[Any], 
        deployment_name: str | None = None, 
        **kwargs: Any
    ) -> dict[str, Any]:
        """
        Executes a chat completion request.
        """
        target_deployment = deployment_name or self.default_deployment
        
        try:
            response = await self.client.chat.completions.create(
                model=target_deployment,
                messages=messages,
                **kwargs
            )
            # In Phase 1 we return the raw dict, later phases may parse with Pydantic
            return response.model_dump()
            
        except Exception as e:
            logger.error("azure_chat_failed", deployment=target_deployment, error=str(e))
            raise IntegrationError("AI provider failed to generate a response", details=str(e))

    async def embed(self, text: str, deployment_name: str, **kwargs: Any) -> list[float]:
        """
        Executes an embedding request. Stub for future phases.
        """
        try:
            response = await self.client.embeddings.create(
                model=deployment_name,
                input=text,
                **kwargs
            )
            return response.data[0].embedding
        except Exception as e:
            logger.error("azure_embedding_failed", deployment=deployment_name, error=str(e))
            raise IntegrationError("AI provider failed to generate embeddings", details=str(e))
