from typing import Any

import structlog
from openai import AsyncAzureOpenAI, AsyncOpenAI

from app.core.config import get_settings
from app.core.exceptions import AppError

logger = structlog.get_logger()


class IntegrationError(AppError):
    """Raised when an external AI integration fails."""
    def __init__(self, message: str, details: Any = None):
        super().__init__(502, "INTEGRATION_ERROR", message, details)


# ---------------------------------------------------------------------------
# Provider A — Cynerza Unified Endpoint (OpenAI SDK-compatible)
# ---------------------------------------------------------------------------

class CynerzaClient:
    """
    Wraps the Cynerza unified endpoint using the standard OpenAI SDK.
    Serves: GPT-OSS-120B, DeepSeek-V3.1, DeepSeek-R1-0528,
            text-embedding-3-small, FLUX-1.1-pro.
    """

    def __init__(self) -> None:
        settings = get_settings()
        self.client = AsyncOpenAI(
            base_url=settings.CYNERZA_BASE_URL,
            api_key=settings.CYNERZA_API_KEY,
        )

    async def chat(
        self,
        messages: list[Any],
        model: str,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Executes a chat completion request via Cynerza."""
        try:
            response = await self.client.chat.completions.create(
                model=model,
                messages=messages,
                **kwargs,
            )
            return response.model_dump()
        except Exception as e:
            logger.error("cynerza_chat_failed", model=model, error=str(e))
            raise IntegrationError("Cynerza provider failed to generate a response", details=str(e)) from e

    async def embed(self, text: str, model: str, **kwargs: Any) -> list[float]:
        """Generates embeddings via Cynerza."""
        try:
            response = await self.client.embeddings.create(
                model=model,
                input=text,
                **kwargs,
            )
            return response.data[0].embedding
        except Exception as e:
            logger.error("cynerza_embedding_failed", model=model, error=str(e))
            raise IntegrationError("Cynerza provider failed to generate embeddings", details=str(e)) from e


# ---------------------------------------------------------------------------
# Provider B — Azure GPT-4.1 (isolated resource)
# ---------------------------------------------------------------------------

class AzureGPT4Client:
    """
    Wraps the isolated Azure OpenAI resource for GPT-4.1.
    Only handles chat completions — embeddings are not served here.
    """

    def __init__(self) -> None:
        settings = get_settings()
        self.client = AsyncAzureOpenAI(
            azure_endpoint=settings.GPT4_BASE_URL,
            api_key=settings.GPT4_API_KEY,
            api_version=settings.GPT4_API_VERSION,
        )

    async def chat(
        self,
        messages: list[Any],
        model: str,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Executes a chat completion request via Azure GPT-4.1."""
        try:
            response = await self.client.chat.completions.create(
                model=model,
                messages=messages,
                **kwargs,
            )
            return response.model_dump()
        except Exception as e:
            logger.error("azure_gpt4_chat_failed", model=model, error=str(e))
            raise IntegrationError("Azure GPT-4.1 provider failed to generate a response", details=str(e)) from e
