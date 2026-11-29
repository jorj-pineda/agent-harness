from __future__ import annotations

import json
import os
from collections.abc import Callable
from typing import Any

import httpx
import pytest

from providers.anthropic import AnthropicProvider
from providers.base import ChatMessage, ChatProvider, Embedder, ProviderError, ToolSpec
from tests._cassette import CassetteTransport

# ---------------------------------------------------------------------------
# Original inline-mock helpers (kept for tests that verify request-body shape)
# ---------------------------------------------------------------------------


def _messages_response(payload: dict[str, Any]) -> tuple[httpx.AsyncClient, dict[str, Any]]:
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["method"] = request.method
        captured["url"] = str(request.url)
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(200, json=payload, request=request)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return client, captured


# ---------------------------------------------------------------------------
# Cassette-backed happy-path tests
# ---------------------------------------------------------------------------


async def test_paused_response_cannot_claim_completion_or_automatically_resume():
    from harness.loop import run_turn
    from harness.state import Session
    from harness.trace import ResponseTrace
    from tools import ToolRegistry

    http_client, captured = _messages_response(
        {
            "id": "msg_paused",
            "type": "message",
            "role": "assistant",
            "content": [{"type": "text", "text": "Still working"}],
            "model": "fixture",
            "stop_reason": "pause_turn",
            "stop_sequence": None,
            "usage": {"input_tokens": 5, "output_tokens": 2},
        }
    )
    provider = AnthropicProvider(api_key="test", model="fixture", http_client=http_client)
    trace = []
    try:
        result = await run_turn(
            session=Session(),
            user_input="Inspect",
            provider=provider,
            registry=ToolRegistry(),
            trace=trace,
            max_completion_retries=1,
        )
    finally:
        await provider.aclose()
    assert result.completion_status == "incomplete"
    assert result.completion_reason == "The provider reported an error finish reason."
    assert result.answer == "Still working"
    responses = [item for item in trace if isinstance(item, ResponseTrace)]
    assert len(responses) == 1
    assert responses[0].finish_reason == "error"
    assert responses[0].usage.completion_tokens == 2
    assert captured["body"]["messages"] == [{"role": "user", "content": "Inspect"}]


async def test_cassette_chat_plain_text(
    cassette: Callable[..., CassetteTransport],
) -> None:
    transport = cassette("anthropic_chat_plain")
    http_client = httpx.AsyncClient(transport=transport)
    provider = AnthropicProvider(
        api_key="test",
        model="claude-sonnet-4-6",
        http_client=http_client,
    )

    resp = await provider.chat([ChatMessage(role="user", content="hi")])

    assert resp.content == "hello there"
    assert resp.tool_calls == []
    assert resp.finish_reason == "stop"
    assert resp.usage.prompt_tokens == 9
    assert resp.usage.completion_tokens == 3
    assert resp.model == "claude-sonnet-4-6"
    assert resp.latency_ms >= 0.0


async def test_cassette_chat_tool_call(
    cassette: Callable[..., CassetteTransport],
) -> None:
    transport = cassette("anthropic_chat_tool_call")
    http_client = httpx.AsyncClient(transport=transport)
    provider = AnthropicProvider(
        api_key="test",
        model="claude-sonnet-4-6",
        http_client=http_client,
    )
    tool = ToolSpec(
        name="sql_query",
        description="read-only SQL",
        parameters_schema={"type": "object", "properties": {"sql": {"type": "string"}}},
    )

    resp = await provider.chat([ChatMessage(role="user", content="how many?")], tools=[tool])

    assert resp.content == ""
    assert resp.finish_reason == "tool_use"
    assert len(resp.tool_calls) == 1
    call = resp.tool_calls[0]
    assert call.id == "toolu_abc123"
    assert call.name == "sql_query"
    assert call.arguments == {"sql": "SELECT 1"}


async def test_cassette_chat_http_error(
    cassette: Callable[..., CassetteTransport],
) -> None:
    transport = cassette("anthropic_chat_error")
    http_client = httpx.AsyncClient(transport=transport)
    provider = AnthropicProvider(
        api_key="test",
        model="claude-sonnet-4-6",
        max_retries=0,
        http_client=http_client,
    )

    with pytest.raises(ProviderError):
        await provider.chat([ChatMessage(role="user", content="hi")])


# ---------------------------------------------------------------------------
# Inline-mock tests (verify request body shape and edge cases)
# ---------------------------------------------------------------------------


async def test_chat_plain_text_response() -> None:
    http_client, captured = _messages_response(
        {
            "id": "msg_01",
            "type": "message",
            "role": "assistant",
            "content": [{"type": "text", "text": "hello there"}],
            "model": "claude-sonnet-4-6",
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "usage": {"input_tokens": 9, "output_tokens": 3},
        }
    )
    provider = AnthropicProvider(
        api_key="test",
        model="claude-sonnet-4-6",
        http_client=http_client,
    )

    resp = await provider.chat([ChatMessage(role="user", content="hi")])

    body = captured["body"]
    assert body["model"] == "claude-sonnet-4-6"
    assert body["messages"] == [{"role": "user", "content": "hi"}]
    assert body["max_tokens"] == 4096
    assert body["temperature"] == 0.0
    assert "system" not in body
    assert "tools" not in body

    assert resp.content == "hello there"
    assert resp.tool_calls == []
    assert resp.finish_reason == "stop"
    assert resp.usage.prompt_tokens == 9
    assert resp.usage.completion_tokens == 3
    assert resp.model == "claude-sonnet-4-6"
    assert resp.latency_ms >= 0.0


async def test_chat_system_message_becomes_top_level_parameter() -> None:
    http_client, captured = _messages_response(
        {
            "id": "msg_02",
            "type": "message",
            "role": "assistant",
            "content": [{"type": "text", "text": "ok"}],
            "model": "claude-sonnet-4-6",
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "usage": {"input_tokens": 5, "output_tokens": 1},
        }
    )
    provider = AnthropicProvider(api_key="test", model="claude-sonnet-4-6", http_client=http_client)

    await provider.chat(
        [
            ChatMessage(role="system", content="be brief"),
            ChatMessage(role="user", content="hi"),
        ]
    )

    body = captured["body"]
    assert body["system"] == "be brief"
    assert body["messages"] == [{"role": "user", "content": "hi"}]


async def test_chat_tool_use_block_maps_to_tool_call() -> None:
    http_client, captured = _messages_response(
        {
            "id": "msg_03",
            "type": "message",
            "role": "assistant",
            "content": [
                {
                    "type": "tool_use",
                    "id": "toolu_abc123",
                    "name": "sql_query",
                    "input": {"sql": "SELECT 1"},
                }
            ],
            "model": "claude-sonnet-4-6",
            "stop_reason": "tool_use",
            "stop_sequence": None,
            "usage": {"input_tokens": 42, "output_tokens": 7},
        }
    )
    provider = AnthropicProvider(api_key="test", model="claude-sonnet-4-6", http_client=http_client)
    tool = ToolSpec(
        name="sql_query",
        description="read-only SQL",
        parameters_schema={"type": "object", "properties": {"sql": {"type": "string"}}},
    )

    resp = await provider.chat([ChatMessage(role="user", content="how many?")], tools=[tool])

    body = captured["body"]
    assert body["tools"] == [
        {
            "name": "sql_query",
            "description": "read-only SQL",
            "input_schema": {
                "type": "object",
                "properties": {"sql": {"type": "string"}},
            },
        }
    ]

    assert resp.content == ""
    assert resp.finish_reason == "tool_use"
    assert len(resp.tool_calls) == 1
    call = resp.tool_calls[0]
    assert call.id == "toolu_abc123"
    assert call.name == "sql_query"
    assert call.arguments == {"sql": "SELECT 1"}


async def test_chat_max_tokens_override_wins() -> None:
    http_client, captured = _messages_response(
        {
            "id": "msg_04",
            "type": "message",
            "role": "assistant",
            "content": [{"type": "text", "text": "ok"}],
            "model": "claude-sonnet-4-6",
            "stop_reason": "max_tokens",
            "stop_sequence": None,
            "usage": {"input_tokens": 5, "output_tokens": 128},
        }
    )
    provider = AnthropicProvider(
        api_key="test",
        model="claude-sonnet-4-6",
        default_max_tokens=1024,
        http_client=http_client,
    )

    resp = await provider.chat(
        [ChatMessage(role="user", content="go")], temperature=0.7, max_tokens=128
    )

    body = captured["body"]
    assert body["max_tokens"] == 128
    assert body["temperature"] == 0.7
    assert resp.finish_reason == "length"


async def test_chat_tool_result_message_is_user_role() -> None:
    http_client, captured = _messages_response(
        {
            "id": "msg_05",
            "type": "message",
            "role": "assistant",
            "content": [{"type": "text", "text": "done"}],
            "model": "claude-sonnet-4-6",
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "usage": {"input_tokens": 10, "output_tokens": 2},
        }
    )
    provider = AnthropicProvider(api_key="test", model="claude-sonnet-4-6", http_client=http_client)

    await provider.chat(
        [
            ChatMessage(role="user", content="query please"),
            ChatMessage(role="tool", content="42", tool_call_id="toolu_abc123"),
        ]
    )

    assert captured["body"]["messages"] == [
        {"role": "user", "content": "query please"},
        {
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": "toolu_abc123", "content": "42"}],
        },
    ]


async def test_chat_http_error_wraps_in_provider_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            400,
            json={"type": "error", "error": {"type": "invalid_request_error", "message": "boom"}},
            request=request,
        )

    http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    provider = AnthropicProvider(
        api_key="test",
        model="claude-sonnet-4-6",
        max_retries=0,
        http_client=http_client,
    )

    with pytest.raises(ProviderError):
        await provider.chat([ChatMessage(role="user", content="hi")])


def test_anthropic_satisfies_chat_protocol_only() -> None:
    provider = AnthropicProvider(api_key="test", model="claude-sonnet-4-6")
    assert isinstance(provider, ChatProvider)
    assert not isinstance(provider, Embedder)


# ---------------------------------------------------------------------------
# Live tests — require a real Anthropic API key (pytest -m live)
# ---------------------------------------------------------------------------

_has_anthropic_key = pytest.mark.skipif(
    not os.environ.get("ANTHROPIC_API_KEY", ""),
    reason="ANTHROPIC_API_KEY not set — set it to run live Anthropic tests",
)


@pytest.mark.live
@_has_anthropic_key
async def test_live_anthropic_chat() -> None:
    """Smoke test: send a one-turn chat to the real Anthropic API.

    Run with: ANTHROPIC_API_KEY=sk-... pytest -m live -k anthropic
    This is the call that the anthropic_chat_plain cassette was derived from.
    """
    provider = AnthropicProvider(
        api_key=os.environ["ANTHROPIC_API_KEY"],
        model="claude-sonnet-4-6",
    )
    try:
        resp = await provider.chat(
            [ChatMessage(role="user", content="Reply with exactly one word: hello")],
            max_tokens=16,
        )
        assert resp.content.strip() != ""
        assert resp.finish_reason in ("stop", "length")
        assert "claude" in resp.model
    finally:
        await provider.aclose()


@pytest.mark.parametrize("tool_input", [[], "private-marker", 42])
async def test_invalid_anthropic_tool_input_is_not_coerced_to_empty_arguments(tool_input):
    client, _ = _messages_response(
        {
            "id": "invalid",
            "type": "message",
            "role": "assistant",
            "model": "fixture",
            "stop_reason": "tool_use",
            "usage": {"input_tokens": 1, "output_tokens": 1},
            "content": [
                {"type": "tool_use", "id": "tool", "name": "list_dir", "input": tool_input}
            ],
        }
    )
    provider = AnthropicProvider(api_key="test", model="fixture", http_client=client)
    try:
        with pytest.raises(ProviderError, match="must be a JSON object") as error:
            await provider.chat([ChatMessage(role="user", content="hi")])
        assert "private-marker" not in str(error.value)
    finally:
        await provider.aclose()
