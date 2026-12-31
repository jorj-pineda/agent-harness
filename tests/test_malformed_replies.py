"""A reply the adapter cannot read is a provider failure, not an internal crash."""

import httpx
import pytest

from providers.anthropic import AnthropicProvider
from providers.base import ChatMessage, ProviderError
from providers.ollama import OllamaProvider
from providers.openai import OpenAIProvider


def _provider(name, transport):
    if name == "ollama":
        return OllamaProvider(
            host="http://fake", model="fixture", embed_model="fixture", transport=transport
        )
    client = httpx.AsyncClient(transport=transport)
    if name == "anthropic":
        return AnthropicProvider(api_key="fixture", model="fixture", http_client=client)
    return OpenAIProvider(api_key="fixture", model="fixture", http_client=client)


def _ollama(**message):
    return {"message": {"content": "private-marker", **message}, "done": True}


def _openai(message):
    return {"model": "fixture", "choices": [{"finish_reason": "stop", "message": message}]}


def _anthropic(**fields):
    usage = {"input_tokens": 1, "output_tokens": 1}
    block = {"type": "tool_use", "id": "a", "name": None, "input": {}}
    return {"model": "fixture", "content": [block], "usage": usage, **fields}


@pytest.mark.parametrize(
    ("name", "body"),
    [
        ("ollama", _ollama(tool_calls=[{}])),
        ("ollama", _ollama(tool_calls=[{"function": {"name": None}}])),
        ("ollama", _ollama(tool_calls=["private-marker"])),
        ("ollama", _ollama(content=["private-marker"])),
        ("ollama", {**_ollama(), "eval_count": "private-marker"}),
        ("openai", _openai(None)),
        ("openai", _openai({"content": ["private-marker"]})),
        ("openai", _openai({"tool_calls": [{"id": "a", "type": "function"}]})),
        ("anthropic", _anthropic()),
        ("anthropic", _anthropic(content=[], model=["private-marker"])),
        ("anthropic", _anthropic(content=None)),
        ("anthropic", _anthropic(content=[], usage=None)),
    ],
)
async def test_unreadable_reply_is_a_provider_failure_without_its_text(name, body, recwarn):
    provider = _provider(name, httpx.MockTransport(lambda req: httpx.Response(200, json=body)))
    with pytest.raises(ProviderError, match="reply the harness could not read") as error:
        await provider.chat([ChatMessage(role="user", content="hi")])
    await provider.aclose()
    assert "private-marker" not in str(error.value)
    assert "private-marker" not in "".join(str(warning.message) for warning in recwarn)
    assert error.value.__suppress_context__
    assert error.value.failure.call_observation.duration_ms >= 0


@pytest.mark.parametrize("name", ["openai", "anthropic"])
@pytest.mark.parametrize(
    ("content_type", "content"),
    [
        ("text/html", b"<html>private-marker</html>"),
        ("application/json", b'{"private-marker": '),
        ("application/json", b'"private-marker \xff"'),
    ],
)
async def test_body_that_is_not_an_api_reply_is_a_provider_failure(name, content_type, content):
    reply = httpx.Response(200, headers={"content-type": content_type}, content=content)
    provider = _provider(name, httpx.MockTransport(lambda req: reply))
    with pytest.raises(ProviderError, match="reply the harness could not read") as error:
        await provider.chat([ChatMessage(role="user", content="hi")])
    await provider.aclose()
    assert "private-marker" not in str(error.value)
    assert error.value.failure.call_observation.duration_ms >= 0
