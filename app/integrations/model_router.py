from dataclasses import dataclass
from typing import Any

import structlog

from app.core.config import get_settings
from app.integrations.azure_client import AzureGPT4Client, CynerzaClient, IntegrationError

logger = structlog.get_logger()


@dataclass
class ModelRequest:
    """Standardized inputs for invoking an AI model."""
    messages: list[dict[str, str]]
    temperature: float = 0.7
    max_tokens: int | None = None
    stream: bool = False


@dataclass
class ModelResponse:
    """Standardized output from an AI model invocation."""
    content: str
    usage: dict[str, int]
    raw_response: dict[str, Any]


class ModelRouter:
    """
    Central chokepoint for all AI model requests.

    Services interact via roles only (e.g. role="reasoning").
    The router resolves:  role → deployment → provider → client.
    """

    def __init__(self) -> None:
        settings = get_settings()

        # Routing maps (single source of truth from config)
        self._deployment_map = settings.DEPLOYMENT_MAP
        self._provider_map = settings.PROVIDER_MAP

        # Provider clients (keyed by provider identifier)
        self._clients: dict[str, CynerzaClient | AzureGPT4Client] = {
            "cynerza": CynerzaClient(),
            "azure_gpt4": AzureGPT4Client(),
        }

    # ------------------------------------------------------------------
    # Internal resolution
    # ------------------------------------------------------------------

    def _resolve(self, role: str) -> tuple[str, CynerzaClient | AzureGPT4Client]:
        """
        Resolves a role to its deployment name and the correct provider client.

        role → DEPLOYMENT_MAP → deployment
        deployment → PROVIDER_MAP → provider key
        provider key → _clients → client instance
        """
        deployment = self._deployment_map.get(role)
        if deployment is None:
            raise IntegrationError(f"Unknown model role: '{role}'", details=f"Valid roles: {list(self._deployment_map)}")

        provider = self._provider_map.get(deployment)
        if provider is None:
            raise IntegrationError(f"No provider mapped for deployment: '{deployment}'", details=f"Valid deployments: {list(self._provider_map)}")

        client = self._clients.get(provider)
        if client is None:
            raise IntegrationError(f"No client registered for provider: '{provider}'")

        return deployment, client

    # ------------------------------------------------------------------
    # Public API (role-based)
    # ------------------------------------------------------------------

    async def generate(self, request: ModelRequest, role: str) -> ModelResponse:
        """
        Routes a chat completion request to the correct provider based on role.
        """
        deployment, client = self._resolve(role)

        raw_response = await client.chat(
            messages=request.messages,
            model=deployment,
            temperature=request.temperature,
            max_tokens=request.max_tokens,
            stream=request.stream,
        )

        try:
            content = raw_response["choices"][0]["message"]["content"]
            usage = raw_response.get("usage", {})
            return ModelResponse(content=content, usage=usage, raw_response=raw_response)
        except (KeyError, IndexError) as e:
            raise IntegrationError("Failed to parse AI provider response structure", details=str(e)) from e

    async def embed(self, text: str, role: str = "embedding") -> list[float]:
        """
        Generates semantic embeddings using the provider resolved from the role.
        """
        deployment, client = self._resolve(role)

        if not hasattr(client, "embed"):
            raise IntegrationError(f"Provider for role '{role}' does not support embeddings")

        return await client.embed(text=text, model=deployment)
