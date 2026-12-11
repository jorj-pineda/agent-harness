"""Provider package: public types, protocols, and backend factory.

Higher layers import from here only. They never import a concrete backend
module, so adding a new backend is a single-file change: implement the
protocol, add a case to the factory.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .base import (
    ChatMessage,
    ChatProvider,
    Embedder,
    FinishReason,
    ProviderError,
    ProviderFailure,
    ProviderResponse,
    Role,
    TokenUsage,
    ToolCall,
    ToolSpec,
)

if TYPE_CHECKING:
    from .anthropic import AnthropicProvider
    from .ollama import OllamaProvider
    from .openai import OpenAIProvider

__all__ = [
    "AnthropicProvider",
    "ChatMessage",
    "ChatProvider",
    "Embedder",
    "FinishReason",
    "OllamaProvider",
    "OpenAIProvider",
    "ProviderError",
    "ProviderFailure",
    "ProviderResponse",
    "Role",
    "TokenUsage",
    "ToolCall",
    "ToolSpec",
    "compatible_transport_options",
    "create_chat_provider",
    "create_embedder",
]


def compatible_transport_options(
    transport: str, *, replay_reasoning_content: bool = False
) -> dict[str, Any]:
    """Only public configured options; never keys or per-conversation values."""
    if transport not in {"generic", "opencode_go"}:
        raise ValueError("Unknown compatible transport")
    options: dict[str, Any] = {}
    if transport == "opencode_go":
        options = {
            "default_headers": {"User-Agent": "agent-harness/0.1"},
            "conversation_header": "x-opencode-session",
            "max_retries": 0,
        }
    if replay_reasoning_content:
        options["replay_reasoning_content"] = True
    return options


def __getattr__(name: str) -> Any:
    """Lazy-load concrete provider backends so unused SDKs stay out of startup."""
    if name == "AnthropicProvider":
        from .anthropic import AnthropicProvider

        return AnthropicProvider
    if name == "OllamaProvider":
        from .ollama import OllamaProvider

        return OllamaProvider
    if name == "OpenAIProvider":
        from .openai import OpenAIProvider

        return OpenAIProvider
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def create_chat_provider(name: str, **kwargs: Any) -> ChatProvider:
    """Return a ChatProvider for the named backend.

    Unknown names raise ValueError — callers should validate config up front.
    """
    match name:
        case "ollama":
            from .ollama import OllamaProvider

            return OllamaProvider(**kwargs)
        case "anthropic":
            from .anthropic import AnthropicProvider

            return AnthropicProvider(**kwargs)
        case "openai":
            from .openai import OpenAIProvider

            return OpenAIProvider(**kwargs)
        case _:
            raise ValueError(f"Unknown chat provider: {name!r}")


def create_embedder(name: str, **kwargs: Any) -> Embedder:
    """Return an Embedder for the named backend.

    Only Ollama currently exposes embeddings; Anthropic has no first-party
    embedding API and OpenAI's is routed separately when we add it.
    """
    match name:
        case "ollama":
            from .ollama import OllamaProvider

            return OllamaProvider(**kwargs)
        case _:
            raise ValueError(f"Unknown embedder: {name!r}")
