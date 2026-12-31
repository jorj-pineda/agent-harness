"""Bad tool arguments come back to the model as a tool error; they never end the turn."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from anthropic.types import Message, ToolUseBlock, Usage

from harness.loop import run_turn
from harness.state import Session, TurnResponse
from providers.anthropic import _response_from_anthropic
from providers.base import ChatProvider
from providers.ollama import OllamaProvider
from providers.openai import OpenAIProvider
from tools import ToolRegistry
from tools.code import register_code_tools
from workspace import Workspace

Requests = list[dict[str, Any]]


def _provider(backend: str, replies: list[object]) -> tuple[ChatProvider, Requests]:
    """Call list_dir with each scripted arguments value, then answer."""
    requests: Requests = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))
        turn = len(requests) - 1
        message: dict[str, Any] = {"role": "assistant", "content": "done"}
        if turn < len(replies):
            call = {"function": {"name": "list_dir", "arguments": replies[turn]}}
            message = {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": f"call-{turn}", "type": "function", **call}],
            }
        if backend == "ollama":
            return httpx.Response(200, json={"message": message}, request=request)
        finish = "tool_calls" if "tool_calls" in message else "stop"
        payload = {
            "id": "fixture",
            "object": "chat.completion",
            "created": 1,
            "model": "fixture",
            "choices": [{"index": 0, "message": message, "finish_reason": finish}],
        }
        return httpx.Response(200, json=payload, request=request)

    transport = httpx.MockTransport(respond)
    if backend == "ollama":
        return (
            OllamaProvider(host="http://f", model="f", embed_model="f", transport=transport),
            requests,
        )
    client = httpx.AsyncClient(transport=transport)
    return OpenAIProvider(api_key="test", model="fixture", http_client=client), requests


async def _turn(
    tmp_path: Path, backend: str, replies: list[object]
) -> tuple[TurnResponse, Requests]:
    (tmp_path / "a.py").write_text("x = 1\n")
    registry = ToolRegistry()
    register_code_tools(registry, workspace=Workspace(root=tmp_path))
    provider, requests = _provider(backend, replies)
    session = Session(session_id="s", user_id="u")
    response = await run_turn(
        session=session,
        user_input="list files",
        provider=provider,
        registry=registry,
        max_identical_tool_calls=2,
    )
    return response, requests


@pytest.mark.parametrize(
    ("backend", "bad", "good"),
    [
        ("openai", '{"path": ', '{"path": "."}'),
        ("openai", "[]", '{"path": "."}'),
        ("openai", "42", '{"path": "."}'),
        ("ollama", '{"path": ', {"path": "."}),
        ("ollama", ["."], {"path": "."}),
        ("ollama", False, {"path": "."}),
        # Parses in Python, but could not be sent back to the provider as history.
        ("openai", '{"path": NaN}', '{"path": "."}'),
        ("ollama", '{"path": 1e999}', {"path": "."}),
        ("openai", "[" * 200_000, '{"path": "."}'),
        ("openai", '{"x": ' + "[" * 260 + "]" * 260 + "}", '{"path": "."}'),
        ("ollama", '{"x": ' + "[" * 260 + "]" * 260 + "}", {"path": "."}),
        ("ollama", '{"path": "\\ud800"}', {"path": "."}),
    ],
)
async def test_malformed_arguments_are_reported_and_the_model_can_retry(
    tmp_path: Path, backend: str, bad: object, good: object
) -> None:
    response, requests = await _turn(tmp_path, backend, [bad, good])
    assert response.completion_status == "completed"
    rejected, retried = response.tool_calls
    assert rejected.result is None
    assert rejected.error is not None and "not executed" in rejected.error
    assert retried.result == [{"path": "a.py", "kind": "file"}]
    assert "single JSON object" in requests[1]["messages"][-1]["content"]
    response.model_dump_json()


async def test_different_malformed_calls_do_not_block_the_corrected_one(tmp_path: Path) -> None:
    response, _ = await _turn(tmp_path, "openai", ["[]", "42", "{}"])
    assert response.completion_status == "completed"
    assert response.tool_calls[-1].result == [{"path": "a.py", "kind": "file"}]


async def test_repeating_the_same_malformed_call_still_stops_the_turn(tmp_path: Path) -> None:
    response, requests = await _turn(tmp_path, "openai", ["[]"] * 5)
    assert response.completion_status == "blocked"
    assert len(requests) == 3


@pytest.mark.filterwarnings("ignore:Pydantic serializer warnings")
def test_anthropic_non_object_input_is_reported_to_the_model() -> None:
    message = Message.model_construct(
        id="m",
        content=[ToolUseBlock.model_construct(id="t", name="list_dir", input=[], type="tool_use")],
        model="fixture",
        role="assistant",
        stop_reason="tool_use",
        usage=Usage(input_tokens=1, output_tokens=1),
    )
    [call] = _response_from_anthropic(message, fallback_model="fixture", latency_ms=0).tool_calls
    assert call.arguments_error is not None


@pytest.mark.parametrize(
    ("backend", "missing"), [("openai", ""), ("openai", "{}"), ("ollama", None), ("ollama", {})]
)
async def test_missing_arguments_still_call_a_tool_with_defaults(
    tmp_path: Path, backend: str, missing: object
) -> None:
    response, _ = await _turn(tmp_path, backend, [missing])
    assert response.tool_calls[0].error is None
    assert response.tool_calls[0].result == [{"path": "a.py", "kind": "file"}]


async def test_ollama_accepts_arguments_sent_as_json_text(tmp_path: Path) -> None:
    response, _ = await _turn(tmp_path, "ollama", ['{"path": "."}'])
    assert response.tool_calls[0].result == [{"path": "a.py", "kind": "file"}]
