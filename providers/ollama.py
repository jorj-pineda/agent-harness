"""Ollama provider: wraps /api/chat and /api/embed via httpx.

Ollama normalizes across local models (Gemma 4, Llama 3.x, Qwen, etc.) into a
single wire format, so per-model tool-calling quirks are Ollama's concern.
From here we consume its documented response shape.

One divergence from OpenAI-style APIs: Ollama does not return a per-call id on
tool_calls. We synthesize one so the harness can thread tool results back.
"""

from __future__ import annotations

import math
import time
import uuid
from typing import Any, Literal

import httpx

from .base import (
    ChatMessage,
    FinishReason,
    ProviderCallObservation,
    ProviderError,
    ProviderFailure,
    ProviderResponse,
    TokenUsage,
    ToolCall,
    ToolSpec,
    UsageFieldState,
    reading_reply,
    reject_unsupported_continuation,
)


class OllamaProvider:
    name = "ollama"

    def __init__(
        self,
        host: str,
        model: str,
        embed_model: str,
        *,
        timeout_seconds: float = 60.0,
        num_ctx: int | None = None,
        think: bool | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._model = model
        self._num_ctx = num_ctx
        self._think = think
        self._embed_model = embed_model
        self._client = httpx.AsyncClient(
            base_url=host.rstrip("/"),
            timeout=timeout_seconds,
            transport=transport,
        )

    async def aclose(self) -> None:
        await self._client.aclose()

    async def chat(
        self,
        messages: list[ChatMessage],
        *,
        tools: list[ToolSpec] | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> ProviderResponse:
        reject_unsupported_continuation(messages)
        options: dict[str, Any] = {"temperature": temperature}
        if max_tokens is not None:
            options["num_predict"] = max_tokens
        if self._num_ctx is not None:
            options["num_ctx"] = self._num_ctx
        body: dict[str, Any] = {
            "model": self._model,
            "messages": [_message_to_ollama(m) for m in messages],
            "stream": False,
            "options": options,
        }
        if tools:
            body["tools"] = [_tool_to_ollama(t) for t in tools]
        if self._think is not None:
            body["think"] = self._think

        start = time.perf_counter()
        try:
            response = await self._client.post("/api/chat", json=body)
            response.raise_for_status()
        except httpx.HTTPError as exc:
            failure = _http_failure(exc).model_copy(
                update={
                    "call_observation": ProviderCallObservation(
                        duration_ms=(time.perf_counter() - start) * 1000
                    )
                }
            )
            raise ProviderError(f"Ollama chat request failed: {exc}", failure=failure) from exc
        latency_ms = (time.perf_counter() - start) * 1000
        try:
            payload = response.json()
        except (ValueError, RecursionError):
            payload = None
        if not isinstance(payload, dict) or not isinstance(payload.get("message"), dict):
            raise ProviderError(
                "Ollama chat returned an invalid message envelope",
                failure=ProviderFailure(
                    call_observation=ProviderCallObservation(duration_ms=latency_ms)
                ),
            )
        with reading_reply("Ollama", latency_ms):
            return _response_from_ollama(payload, fallback_model=self._model, latency_ms=latency_ms)

    async def embed(self, texts: list[str]) -> list[list[float]]:
        try:
            response = await self._client.post(
                "/api/embed",
                json={"model": self._embed_model, "input": texts},
            )
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise ProviderError(
                f"Ollama embed request failed: {exc}", failure=_http_failure(exc)
            ) from exc
        try:
            data = response.json()
            embeddings = data.get("embeddings") if isinstance(data, dict) else None
            if not isinstance(embeddings, list) or len(embeddings) != len(texts):
                raise ValueError
            vectors: list[list[float]] = []
            for row in embeddings:
                if (
                    not isinstance(row, list)
                    or not row
                    or (vectors and len(row) != len(vectors[0]))
                    or any(type(value) not in (float, int) for value in row)
                ):
                    raise ValueError
                vector = list(map(float, row))
                if not all(map(math.isfinite, vector)):
                    raise ValueError
                vectors.append(vector)
        except (ValueError, OverflowError):
            raise ProviderError("Ollama embed returned invalid vectors") from None
        return vectors


def _http_failure(exc: httpx.HTTPError) -> ProviderFailure:
    if isinstance(exc, httpx.HTTPStatusError):
        return ProviderFailure(kind="http_status", http_status=exc.response.status_code)
    if isinstance(exc, httpx.ReadTimeout):
        return ProviderFailure(kind="read_timeout")
    if isinstance(exc, httpx.ConnectTimeout):
        return ProviderFailure(kind="connect_timeout")
    if isinstance(exc, httpx.WriteTimeout):
        return ProviderFailure(kind="write_timeout")
    if isinstance(exc, httpx.PoolTimeout):
        return ProviderFailure(kind="pool_timeout")
    if isinstance(exc, httpx.TimeoutException):
        return ProviderFailure(kind="timeout")
    if isinstance(exc, httpx.NetworkError):
        return ProviderFailure(kind="connection")
    return ProviderFailure()


def _message_to_ollama(m: ChatMessage) -> dict[str, Any]:
    out: dict[str, Any] = {"role": m.role, "content": m.content}
    if m.role == "tool" and m.tool_name:
        out["tool_name"] = m.tool_name
    if m.tool_calls:
        out["tool_calls"] = [
            {
                "type": "function",
                "function": {"name": tc.name, "arguments": tc.arguments},
            }
            for tc in m.tool_calls
        ]
    return out


def _tool_to_ollama(tool: ToolSpec) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": tool.name,
            "description": tool.description,
            "parameters": tool.parameters_schema,
        },
    }


def _response_from_ollama(
    payload: dict[str, Any], *, fallback_model: str, latency_ms: float
) -> ProviderResponse:
    message = payload.get("message", {}) or {}
    raw_tool_calls = message.get("tool_calls") or []
    tool_calls = [
        ToolCall.from_model(
            id=f"call_{uuid.uuid4().hex[:12]}",
            name=tc["function"]["name"],
            arguments=tc["function"].get("arguments"),
        )
        for tc in raw_tool_calls
    ]

    thinking = message.get("thinking")
    finish: FinishReason
    # Ollama gives up on a reply that repeats one token by answering 200 with the last
    # partial chunk, so `done: false` is the only sign that the reply never finished.
    if payload.get("done") is False:
        finish = "error"
    elif payload.get("done_reason") == "length":
        finish = "length"
    elif tool_calls:
        finish = "tool_use"
    else:
        finish = "stop"

    return ProviderResponse(
        content=message.get("content", "") or "",
        tool_calls=tool_calls,
        finish_reason=finish,
        usage=TokenUsage(
            prompt_tokens=payload.get("prompt_eval_count"),
            completion_tokens=payload.get("eval_count"),
        ),
        model=payload.get("model") or fallback_model,
        latency_ms=latency_ms,
        raw=payload,
        call_observation=ProviderCallObservation(
            duration_ms=latency_ms,
            prompt_usage_field=_field_state(payload, "prompt_eval_count"),
            completion_usage_field=_field_state(payload, "eval_count"),
            terminal_reason=_terminal_reason(payload),
            content_empty=not bool(message.get("content", "") or ""),
            tool_call_count=len(tool_calls),
            thinking_chars=len(thinking) if isinstance(thinking, str) else None,
        ),
    )


def _field_state(payload: dict[str, Any], key: str) -> UsageFieldState:
    if key not in payload:
        return "absent"
    return "null" if payload[key] is None else "present"


def _terminal_reason(
    payload: dict[str, Any],
) -> Literal["absent", "null", "stop", "length", "other"]:
    if "done_reason" not in payload:
        return "absent"
    value = payload["done_reason"]
    if value is None:
        return "null"
    if value == "stop":
        return "stop"
    if value == "length":
        return "length"
    return "other"
