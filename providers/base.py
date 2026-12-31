"""Provider-agnostic types and protocols for chat/embedding backends.

Nothing above `providers/` may import a specific backend. Model-specific quirks
(Gemma 4 tool-call format vs Anthropic tool_use blocks vs OpenAI tool_calls)
are normalized here at the boundary.
"""

from __future__ import annotations

import json
import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any, Literal, Protocol, Self, runtime_checkable

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SerializerFunctionWrapHandler,
    field_validator,
    model_serializer,
    model_validator,
)

Role = Literal["system", "user", "assistant", "tool"]
FinishReason = Literal["stop", "tool_use", "length", "content_filter", "error"]


# What the SDKs raise for a JSON body they cannot decode, before returning any reply.
UNDECODABLE_BODY = (json.JSONDecodeError, UnicodeDecodeError)

INVALID_TOOL_ARGUMENTS = (
    "Tool not executed: its arguments were not one valid JSON object. "
    "Resend the call with every argument inside a single JSON object."
)

# Pydantic cannot serialize a saved session much deeper than 200 levels.
MAX_ARGUMENT_NESTING = 64


def _nesting(value: object) -> int:
    if not isinstance(value, dict | list):
        return 0
    children = value.values() if isinstance(value, dict) else value
    return 1 + max(map(_nesting, children), default=0)


class ToolCall(BaseModel):
    """A tool invocation requested by the model.

    `arguments` is the raw model-emitted object; JSON-schema validation
    against the tool spec happens in the tool registry, not here.
    `arguments_error` marks arguments that were not a usable object: the harness
    reports it to the model instead of running the tool, so one bad call cannot end
    a turn. The text the model sent is kept under `_raw`.
    """

    id: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    arguments_error: str | None = Field(default=None, exclude=True)

    @classmethod
    def from_model(cls, *, id: str, name: str, arguments: object) -> ToolCall:
        """Accept an object or its JSON text; missing arguments mean an empty object."""
        if arguments is None or arguments == "":
            return cls(id=id, name=name)
        try:
            parsed = json.loads(arguments) if isinstance(arguments, str) else arguments
            # The call is sent back as history, so it must survive strict JSON and UTF-8.
            json.dumps(parsed, allow_nan=False, ensure_ascii=False).encode()
            if _nesting(parsed) > MAX_ARGUMENT_NESTING:
                parsed = None
        except (ValueError, RecursionError):
            parsed = None
        if isinstance(parsed, dict):
            return cls(id=id, name=name, arguments=parsed)
        raw = arguments if isinstance(arguments, str) else json.dumps(arguments)
        return cls(
            id=id,
            name=name,
            arguments={"_raw": raw.encode(errors="backslashreplace").decode()},
            arguments_error=INVALID_TOOL_ARGUMENTS,
        )


class ContinuationState(BaseModel):
    """Opaque assistant replay data, distinct from answer text or instructions."""

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    format: Literal["openai-reasoning-content-v1"]
    text: str = Field(strict=True, max_length=65536)

    @field_validator("text")
    @classmethod
    def bounded_utf8(cls, value: str) -> str:
        if len(value.encode("utf-8")) > 65536:
            raise ValueError("Assistant continuation exceeds 65536 UTF-8 bytes")
        return value


class ChatMessage(BaseModel):
    role: Role
    content: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    tool_call_id: str | None = None
    tool_name: str | None = Field(
        default=None,
        description="Tool name for role=tool messages (Ollama wire format).",
    )
    continuation: ContinuationState | None = None

    @model_validator(mode="after")
    def assistant_continuation_only(self) -> Self:
        if self.continuation is not None and self.role != "assistant":
            raise ValueError("Continuation state belongs only to assistant messages")
        return self

    @model_serializer(mode="wrap")
    def serialize_message(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        data: dict[str, Any] = handler(self)
        # Keep legacy transcripts and normalized input identities byte-compatible.
        if self.continuation is None:
            data.pop("continuation", None)
        return data


class ToolSpec(BaseModel):
    name: str
    description: str
    parameters_schema: dict[str, Any]


class TokenUsage(BaseModel):
    prompt_tokens: int | None = Field(default=None, ge=0, strict=True)
    completion_tokens: int | None = Field(default=None, ge=0, strict=True)


UsageFieldState = Literal["absent", "null", "present"]


class ProviderCallObservation(BaseModel):
    """Allowlisted boundary metadata, never payload text or backend attestation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    duration_ms: float = Field(
        ge=0,
        allow_inf_nan=False,
        strict=True,
        description=(
            "Adapter HTTP post/status-check duration; includes transport waiting, not pure "
            "inference, first-byte latency, response parsing or a hard return deadline."
        ),
    )
    prompt_usage_field: UsageFieldState | None = None
    completion_usage_field: UsageFieldState | None = None
    terminal_reason: Literal["absent", "null", "stop", "length", "other"] | None = Field(
        default=None,
        description="Allowlisted native terminal field; separate from normalized finish reason.",
    )
    content_empty: bool | None = Field(default=None, strict=True)
    tool_call_count: int | None = Field(default=None, ge=0, strict=True)
    thinking_chars: int | None = Field(
        default=None,
        ge=0,
        strict=True,
        description="Length of the thinking text the adapter dropped; null if unreported.",
    )


class ProviderResponse(BaseModel):
    content: str
    tool_calls: list[ToolCall] = Field(default_factory=list)
    finish_reason: FinishReason
    usage: TokenUsage = Field(default_factory=TokenUsage)
    model: str
    latency_ms: float
    raw: dict[str, Any] = Field(default_factory=dict)
    call_observation: ProviderCallObservation | None = None
    continuation: ContinuationState | None = None

    @model_serializer(mode="wrap")
    def serialize_response(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        data: dict[str, Any] = handler(self)
        if self.continuation is None:
            data.pop("continuation", None)
        return data


@runtime_checkable
class ChatProvider(Protocol):
    name: str

    async def chat(
        self,
        messages: list[ChatMessage],
        *,
        tools: list[ToolSpec] | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> ProviderResponse: ...


@runtime_checkable
class ConversationProvider(Protocol):
    """Optional pure binding; the original provider still owns resources."""

    def for_conversation(self, conversation_id: str) -> ChatProvider: ...


@runtime_checkable
class Embedder(Protocol):
    name: str

    async def embed(self, texts: list[str]) -> list[list[float]]: ...


class ProviderFailure(BaseModel):
    """Allowlisted observations only; never raw exception/request/response text."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal[
        "read_timeout",
        "connect_timeout",
        "write_timeout",
        "pool_timeout",
        "timeout",
        "connection",
        "http_status",
        "unknown",
    ] = "unknown"
    http_status: int | None = Field(default=None, strict=True, ge=100, le=599)
    call_observation: ProviderCallObservation | None = None


class ProviderError(Exception):
    """Raised by provider implementations for any backend-side failure.

    Keeps provider-specific exception types from leaking upward.
    """

    def __init__(self, message: str = "", *, failure: ProviderFailure | None = None) -> None:
        super().__init__(message)
        self.failure = failure if failure is not None else ProviderFailure()


@contextmanager
def reading_reply(
    provider: str,
    started: float,
    errors: tuple[type[Exception], ...] = (AttributeError, LookupError, TypeError, ValueError),
) -> Iterator[None]:
    """Turn a reply of the wrong shape into a provider failure.

    `started` is the `time.perf_counter()` value from before the request.

    Servers can answer 200 with anything, and the SDKs do not validate it. Validation errors
    quote the reply, so only the error type is kept.
    """
    try:
        yield
    except errors as exc:
        raise ProviderError(
            f"{provider} sent a reply the harness could not read ({type(exc).__name__})",
            failure=ProviderFailure(
                call_observation=ProviderCallObservation(
                    duration_ms=(time.perf_counter() - started) * 1000
                )
            ),
        ) from None


def reject_unsupported_continuation(messages: list[ChatMessage]) -> None:
    """Do not silently drop replay data or send it through a different protocol."""
    if any(message.continuation is not None for message in messages):
        raise ProviderError(
            "This provider configuration cannot replay assistant continuation state"
        )
