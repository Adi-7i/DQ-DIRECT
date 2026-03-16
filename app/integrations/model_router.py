from dataclasses import dataclass
from typing import Any

from app.integrations.azure_client import AzureAIClient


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
    Central chokepoint for all AI model requests in the application.
    Supports dynamic fallback, cost-tracking hooks, and vendor abstractions in future phases.
    """

    def __init__(self) -> None:
        self.azure_client = AzureAIClient()

    async def generate(self, request: ModelRequest, use_reasoning: bool = False, deployment: str | None = None) -> ModelResponse:
        """
        Routes the request to the optimal model based on parameters.
        Phase 1: Directs immediately to standard Azure OpenAI deployment.
        Phase 2+: Handles intelligent routing (e.g. DeepSeek vs GPT-4 based on `use_reasoning`) and explicit `deployment` overrides.
        """

        # In a real setup, `use_reasoning` might change `deployment_name`
        # to point to a different model (e.g. O1, or DeepSeek if hosted).

        raw_response = await self.azure_client.chat(
            messages=request.messages,
            deployment_name=deployment,
            temperature=request.temperature,
            max_tokens=request.max_tokens,
            stream=request.stream,
        )

        # Standardise the extraction logic
        try:
            content = raw_response["choices"][0]["message"]["content"]
            usage = raw_response.get("usage", {})
            return ModelResponse(content=content, usage=usage, raw_response=raw_response)
        except (KeyError, IndexError) as e:
            from app.integrations.azure_client import IntegrationError
            raise IntegrationError("Failed to parse AI provider response structure", details=str(e)) from e

    async def embed(self, text: str, deployment: str) -> list[float]:
        """
        Generates semantic embeddings using the specified model.
        """
        return await self.azure_client.embed(text=text, deployment_name=deployment)
