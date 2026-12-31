"""Typer CLI entry point for agent-harness.

Commands
--------
serve   Start the FastAPI server (uvicorn wrapper).
chat    Interactive REPL against a running server.
"""

from __future__ import annotations

import json
import math
import os
import re
import shlex
import stat
import sys
import uuid
from pathlib import Path
from typing import Annotated, Any

import typer

from cli._client import AgentClient, TurnSummary, summarize

app = typer.Typer(
    name="agent-harness",
    help="Local coding agent — harness CLI.",
    no_args_is_help=True,
)


_MODEL_ENV_BY_PROVIDER = {
    "ollama": "OLLAMA_MODEL",
    "anthropic": "ANTHROPIC_MODEL",
    "openai": "OPENAI_MODEL",
    "openai_compatible": "OPENAI_COMPATIBLE_MODEL",
}


def _resolve_workspace_arg(workspace: str | None) -> str | None:
    if workspace is None:
        return None
    path = Path(workspace)
    return str(path.resolve()) if not path.is_absolute() else workspace


@app.command()
def serve(
    host: Annotated[str, typer.Option("--host", help="Bind host.")] = "127.0.0.1",
    port: Annotated[int, typer.Option("--port", help="Bind port.")] = 8000,
    reload: Annotated[
        bool, typer.Option("--reload/--no-reload", help="Hot-reload on changes.")
    ] = False,
    provider: Annotated[
        str | None,
        typer.Option(
            "--provider",
            help="Default provider: ollama | anthropic | openai | openai_compatible.",
        ),
    ] = None,
    model: Annotated[
        str | None, typer.Option("--model", help="Model name for the selected provider.")
    ] = None,
    workspace: Annotated[
        str | None,
        typer.Option("--workspace", help="Default workspace directory (relative paths resolved)."),
    ] = None,
    check: Annotated[
        str | None,
        typer.Option(
            "--check",
            help="Verification command (e.g. 'pytest -q'), enabling verification before finish.",
        ),
    ] = None,
    prompt_profile: Annotated[
        str | None,
        typer.Option("--prompt-profile", help="Coding prompt profile: legacy | compact | direct."),
    ] = None,
    toolset: Annotated[
        str | None,
        typer.Option(
            "--toolset",
            help="Coding toolset: full | whole_file | no_plan | no_plan_check | whole_file_check.",
        ),
    ] = None,
) -> None:
    """Start the FastAPI server (uvicorn wrapper)."""
    if provider is not None:
        os.environ["DEFAULT_PROVIDER"] = provider
    if model is not None:
        active_provider = provider or os.environ.get("DEFAULT_PROVIDER", "ollama")
        model_env = _MODEL_ENV_BY_PROVIDER.get(active_provider)
        if model_env is None:
            typer.echo(f"Error: unknown provider {active_provider!r} for --model", err=True)
            raise typer.Exit(code=2)
        os.environ[model_env] = model
    if workspace is not None:
        resolved_workspace = _resolve_workspace_arg(workspace)
        assert resolved_workspace is not None
        os.environ["DEFAULT_WORKSPACE_ROOT"] = resolved_workspace
    if check is not None:
        argv = json.loads(check) if check.lstrip().startswith("[") else shlex.split(check)
        if not isinstance(argv, list) or not argv or not all(isinstance(t, str) for t in argv):
            typer.echo("Error: --check must be a non-empty command string or JSON array", err=True)
            raise typer.Exit(code=2)
        os.environ["PROJECT_CHECK_ARGV"] = json.dumps(argv)
        os.environ["REQUIRE_VERIFICATION_BEFORE_FINISH"] = "true"
    if prompt_profile is not None:
        os.environ["CODING_PROMPT_PROFILE"] = prompt_profile
    if toolset is not None:
        os.environ["CODING_TOOLSET"] = toolset

    import uvicorn  # late import so --help works without spinning up uvicorn

    # Open requests can await app-owned work. Bound HTTP draining so lifespan
    # shutdown can request cancellation and await its review/storage settlement.
    uvicorn.run("api.server:app", host=host, port=port, reload=reload, timeout_graceful_shutdown=5)


def _cancellation_failure(exc: Exception) -> str:
    return (
        f"Cancellation not confirmed ({type(exc).__name__}). Outcome may be unknown; "
        "owned work may still be running or settling. Inspect saved run/session evidence "
        "before new work. No automatic retry was made."
    )


@app.command()
def cancel(
    session_id: str = typer.Argument(..., help="Session with an active turn."),
    base_url: str = typer.Option("http://localhost:8000", "--base-url"),
    user_id: str = typer.Option("cli-user", "--user-id"),
) -> None:
    """Request cancellation; final review is saved after owned work settles."""
    try:
        detail = AgentClient(base_url).cancel(user_id, session_id)
    except Exception as exc:
        typer.echo(_cancellation_failure(exc), err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(_terminal_record(detail))


@app.command()
def chat(
    base_url: str = typer.Option("http://localhost:8000", "--base-url", help="API base URL."),
    user_id: str = typer.Option("cli-user", "--user-id", help="Stable user identifier."),
    checkpoints: bool = typer.Option(
        False, "--checkpoints", help="Save bounded plaintext workspace captures before/after turns."
    ),
    inspection_only: bool = typer.Option(
        False,
        "--inspection-only",
        help="Restrict model tools to file inspection and memory recall.",
    ),
    workspace: str | None = typer.Option(
        None,
        "--workspace",
        help="Path to repo root (relative paths are resolved to absolute paths).",
    ),
    provider: str | None = typer.Option(
        None,
        "--provider",
        help="Provider override: ollama | anthropic | openai | openai_compatible.",
    ),
    response_timeout: int = typer.Option(
        120,
        "--response-timeout",
        min=1,
        max=3600,
        help="Seconds of HTTP read inactivity allowed for chat. Does not change server budgets.",
    ),
) -> None:
    """Interactive REPL — connect to a running agent-harness server and chat."""
    client = AgentClient(base_url, response_timeout=response_timeout)
    try:
        options = {}
        if checkpoints:
            options["checkpoint_turns"] = True
        if inspection_only:
            options["inspection_only"] = True
        session_id = client.create_session(user_id, _resolve_workspace_arg(workspace), **options)
    except Exception as exc:
        typer.echo(f"Error: could not create session — {_terminal_record(str(exc))}", err=True)
        raise typer.Exit(code=1) from exc

    typer.echo(f"Connected  session={_terminal_record(session_id)}")
    if inspection_only:
        typer.echo(
            "Tool policy: inspection only (server acknowledged). No model commands, file edits "
            "or memory writes. Not host process isolation; checks may remain not_run."
        )
    typer.echo(
        "Type your message and press Enter. /check and /retry recover a lost response; "
        "/quit exits.\n"
    )

    pending: tuple[str, str] | None = None
    while True:
        typer.echo("> ", nl=False)
        try:
            line = sys.stdin.readline()
        except KeyboardInterrupt:
            typer.echo("\nBye.")
            break

        if not line:  # EOF (Ctrl-D)
            typer.echo("\nBye.")
            break

        message = line.rstrip("\n").strip()
        if message == "/quit":
            typer.echo("Bye.")
            break
        if not message:
            continue

        recovering = pending is not None
        if message == "/check":
            if pending is None:
                typer.echo("No uncertain submission.")
                continue
            try:
                records = client.runs(user_id, request_id=pending[0])
                if not records:
                    typer.echo("No saved run found. /retry uses the same submission key.")
                    continue
                record = records[0]
                request = record["request"]
                if (
                    len(records) != 1
                    or request["user_id"] != user_id
                    or request["session_id"] != session_id
                    or request["request_id"] != pending[0]
                    or request.get("message") != pending[1]
                    or request.get("provider") != provider
                    or request.get("continuation_source") is not None
                    or request.get("recovery_source") is not None
                ):
                    typer.echo("Saved run does not match the uncertain submission.", err=True)
                    continue
                show_run(record)
                if record["status"] != "running":
                    typer.echo("Review only. Start a new session after inspecting the workspace.")
                    break
            except Exception as exc:
                typer.echo(f"Run lookup failed: {exc}", err=True)
            continue
        if pending is not None:
            if message != "/retry":
                typer.echo(
                    "Outcome unknown. Use /check, /retry, or /quit before starting new work."
                )
                continue
            request_id, message = pending
        else:
            if message == "/retry":
                typer.echo("No uncertain submission.")
                continue
            request_id = uuid.uuid4().hex
            pending = (request_id, message)
        typer.echo(f"  request_id={request_id} (retain this key if the response is lost)")
        try:
            result = client.chat(user_id, session_id, message, provider, request_id=request_id)
        except KeyboardInterrupt:
            try:
                typer.echo(_terminal_record(client.cancel(user_id, session_id)))
            except Exception as exc:
                typer.echo(_cancellation_failure(exc), err=True)
            typer.echo("Inspect saved session review after cleanup. Bye.")
            break
        except Exception as exc:
            typer.echo(f"  error: {_terminal_record(str(exc))}", err=True)
            typer.echo(
                "Outcome unknown. /check reads saved state; "
                "/retry repeats only this keyed submission."
            )
            continue

        pending = None
        show_turn(result)
        if recovering:
            typer.echo(
                "Recovered result is for review. "
                "Start a new session after inspecting the workspace."
            )
            break
        if result.completion_status == "cancelled":
            typer.echo("Cancelled session is read-only. Start a new session after review.")
            break


def show_ignored_entries(data: dict[str, Any] | None) -> None:
    summary = data or {}
    typer.echo(f"  ignored top-level metadata: {summary.get('status', 'not_recorded')}")
    for kind in ("added", "modified", "deleted"):
        if summary.get(kind) or summary.get(kind + "_count"):
            typer.echo(
                f"    {kind}: {summary.get(kind, [])} "
                f"(total {summary.get(kind + '_count', 'unknown')})"
            )
    if summary.get("paths_truncated"):
        typer.echo("    Ignored-entry list truncated; counts cover the full metadata comparison.")
    typer.echo(summary.get("scope_note", "Metadata only; ignored contents are not compared."))


def show_turn(result: TurnSummary) -> None:
    if result.run_id:
        typer.echo(f"  run_id={_terminal_record(result.run_id)}")
    typer.echo(f"\n{_terminal_record(result.answer)}\n")
    typer.echo(
        f"  status={_terminal_record(result.completion_status)}"
        f" checks={_terminal_record(result.verification_status)}"
    )
    if result.completion_reason:
        typer.echo(f"  reason={_terminal_record(result.completion_reason)}")
    typer.echo(
        f"  escalated={result.escalated}"
        f"  provider={_terminal_record(result.provider)}"
        f"  latency={result.latency_ms:.0f}ms"
    )
    typer.echo(
        f"  workspace_review={result.workspace_review_ms:.0f}ms (separate from loop latency)"
        if result.workspace_review_ms is not None
        else "  workspace_review=unmeasured (legacy/low-level/blocked response)"
    )
    typer.echo("  Completion records how the run ended; passed checks cover only the checks run.")
    if result.files_touched:
        typer.echo(f"  files_touched={result.files_touched}")
    changes = _terminal_record(result.workspace_changes)
    if changes.get("status") == "tracked":
        for kind in ("added", "modified", "deleted"):
            if changes.get(kind):
                typer.echo(f"  workspace_{kind}={changes[kind]}")
    elif changes.get("status") == "unavailable":
        typer.echo(f"  workspace_changes=unavailable ({changes.get('reason')})")
    if changes.get("status") != "not_tracked":
        show_ignored_entries(changes.get("ignored_entries"))
    for entry in changes.get("diffs", []):
        typer.echo(f"  turn diff: {entry['path']}")
        if entry.get("reason"):
            typer.echo(f"  diff omitted: {entry['reason']}")
        else:
            typer.echo(entry.get("diff", ""), nl=False)
    if result.token_usage:
        typer.echo(f"  token_usage={result.token_usage}")
    for check in _terminal_record(result.check_attempts):
        typer.echo(
            f"  check={check.get('argv')} status={check.get('status')} "
            f"exit={check.get('exit_code')} relevant={check.get('relevant')} "
            f"stale={check.get('superseded_by_edit')}"
        )
        if check.get("error"):
            typer.echo(f"  check_error={check['error']}")
    for error in result.tool_errors:
        typer.echo(f"  tool_error={_terminal_record(error)}")
    score = "n/a" if result.confidence is None else f"{result.confidence:.2f}"
    typer.echo(f"  legacy_evidence_score={score} (tool heuristic; not patch correctness)")
    typer.echo()


def show_profile_selection(selection: object) -> None:
    """Current server selection only, including explicit direct/unknown distinctions."""
    if selection is None:
        typer.echo("current_model_profile=not_checked_or_legacy_response")
    elif (
        isinstance(selection, dict)
        and selection.get("status") == "direct_settings"
        and selection.get("identity") is None
    ):
        typer.echo("current_model_profile=direct_settings (no named profile selected)")
    else:
        identity = selection.get("identity") if isinstance(selection, dict) else None
        valid = (
            isinstance(selection, dict)
            and selection.get("status") == "selected"
            and isinstance(identity, dict)
            and identity.get("schema_version") == 1
            and all(
                isinstance(identity.get(key), str)
                for key in ("name", "provider", "model", "definition_sha256")
            )
            and len(identity["definition_sha256"]) == 64
            and all(char in "0123456789abcdef" for char in identity["definition_sha256"])
        )
        if valid:
            typer.echo("current_model_profile=selected")
            for key in ("name", "provider", "model", "definition_sha256"):
                typer.echo(f"  {key}={json.dumps(identity[key])}")
        else:
            typer.echo("current_model_profile=unknown_or_inconsistent")
    typer.echo(
        "Current operator configuration only; no switching, inference or settings changes. "
        "Not backend/capability evidence or continuation permission."
    )


def show_repository_instructions(evidence: object, *, saved: bool = False) -> None:
    """Render only known instruction metadata; contents and policy stay server-owned."""
    prefix = "saved" if saved else "current"
    label = f"{prefix}_repository_instructions"
    if evidence is None:
        typer.echo(f"{label}={'unrecorded' if saved else 'not_checked_or_legacy_response'}")
    else:
        status = evidence.get("status") if isinstance(evidence, dict) else None
        valid = (
            isinstance(evidence, dict)
            and evidence.get("policy") == "root-agents-v1"
            and evidence.get("path") == "AGENTS.md"
            and evidence.get("max_bytes") == 8192
            and isinstance(status, str)
            and status in {"disabled", "no_workspace", "missing", "loaded", "unavailable"}
        )
        if valid:
            assert isinstance(evidence, dict)
            size = evidence.get("content_bytes")
            digest = evidence.get("content_sha256")
            issue = evidence.get("issue")
            if status == "loaded":
                valid = (
                    type(size) is int
                    and 0 <= size <= 8192
                    and isinstance(digest, str)
                    and re.fullmatch(r"[a-f0-9]{64}", digest) is not None
                    and issue is None
                )
            else:
                valid = (
                    size is None
                    and digest is None
                    and (
                        isinstance(issue, str)
                        and issue
                        in {"unsafe_or_unreadable", "too_large", "changed", "invalid_utf8"}
                        if status == "unavailable"
                        else issue is None
                    )
                )
        if valid:
            assert isinstance(evidence, dict)
            typer.echo(f"{label}={status} path=AGENTS.md policy=root-agents-v1 max_bytes=8192")
            if status == "loaded":
                typer.echo(
                    f"  content_bytes={evidence['content_bytes']} "
                    f"content_sha256={evidence['content_sha256']}"
                )
            elif status == "unavailable":
                typer.echo(f"  issue={evidence['issue']}")
        else:
            typer.echo(f"{label}=unknown_or_inconsistent")
    typer.echo(
        f"{'Saved run evidence' if saved else 'Current root review'} only; "
        "no parent/nested discovery, instruction contents or settings changes. "
        "No commands, inference or continuation permission. "
        "Enabled runs retain injected text in transcripts/traces."
    )


def show_context_limits(context: dict[str, Any]) -> None:
    """Render server evidence; never derive or apply a budget in the client."""

    def value(name: str) -> str:
        item = context.get(name)
        return "unrecorded" if item is None else json.dumps(item)

    if context.get("context_limit_policy") == "configured-min-v1":
        typer.echo(
            f"effective_context_limit={value('max_context_tokens')} (0 = uncapped by harness)"
        )
    else:
        typer.echo(
            "effective_context_limit=unknown (policy unrecorded or unsupported); "
            f"reported_context_limit={value('max_context_tokens')}"
        )
    typer.echo(
        f"configured_harness_context_limit={value('configured_max_context_tokens')} "
        "(0 disables only this cap)"
    )
    typer.echo(
        f"ollama_requested_context_limit={value('ollama_num_ctx')} "
        "(unrecorded: unset, not applicable or unknown)"
    )
    typer.echo(
        f"configured_request_output_cap={value('configured_request_output_cap')} "
        "(0 disables only this cap)"
    )
    typer.echo(f"context_limit_policy={value('context_limit_policy')}")
    typer.echo(f"prompt_estimate_bytes_per_token={value('prompt_estimate_bytes_per_token')}")
    typer.echo(
        "Manual byte heuristic; higher ratios estimate fewer tokens. "
        "Estimated fit is not backend-attested/tokenizer fit or permission to continue."
    )


def _terminal_record(value: Any) -> Any:
    """Copy saved display data, escaping terminal controls except line feeds and tabs."""
    if isinstance(value, str):
        return "".join(
            json.dumps(char)[1:-1]
            if (ord(char) < 32 and char not in "\n\t") or 127 <= ord(char) <= 159
            else char
            for char in value
        )
    if isinstance(value, dict):
        return {_terminal_record(key): _terminal_record(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_terminal_record(item) for item in value]
    return value


def show_run(record: dict) -> None:
    record = _terminal_record(record)
    typer.echo(f"run_id={record['run_id']} status={record['status']}")
    if record.get("before_checkpoint_id") or record.get("after_checkpoint_id"):
        typer.echo(
            f"before_checkpoint={record.get('before_checkpoint_id') or 'unavailable'} "
            f"after_checkpoint={record.get('after_checkpoint_id') or 'unavailable'} "
            "(scoped content captures; whole-checkpoint restore unsupported)"
        )
    typer.echo(f"task={record['request'].get('message', '')}")
    typer.echo(
        f"session={record['request']['session_id']} request_id={record['request']['request_id']}"
    )
    typer.echo(
        f"provider={record['provider']} model={record.get('configured_model') or 'unrecorded'}"
    )
    profile = record.get("execution_profile")
    show_tool_policy(profile.get("inspection_only") if isinstance(profile, dict) else None)
    if profile is None:
        typer.echo("execution_profile=unrecorded (configuration not captured in this record)")
    else:
        limits = profile["settings"]
        show_repository_instructions(profile.get("repository_instructions"), saved=True)
        typer.echo(
            f"execution_profile=v{profile['schema_version']} "
            f"prompt={profile.get('prompt_version') or 'custom'} "
            f"toolset={limits['coding_toolset']} tools={len(profile['tool_names'])}"
        )
        typer.echo(
            f"  configured_context_limit={limits['max_context_tokens']} "
            f"output_budget={limits['max_completion_tokens_per_turn']} "
            f"tool_budget={limits['max_tool_calls_per_turn']} "
            "(0 disables the corresponding configured cap)"
        )
        show_context_limits(
            {
                "max_context_tokens": profile.get("effective_max_context_tokens"),
                "configured_max_context_tokens": limits.get("max_context_tokens"),
                "ollama_num_ctx": profile.get("ollama_num_ctx"),
                "context_limit_policy": profile.get("context_limit_policy"),
                "prompt_estimate_bytes_per_token": limits.get("prompt_estimate_bytes_per_token"),
                "configured_request_output_cap": limits.get("max_request_output_tokens"),
            }
        )
        typer.echo("  Configured settings only; inspect --json for hashes and full limits.")
    if record.get("error"):
        typer.echo(record["error"])
    if record.get("response") is not None:
        show_turn(summarize(record["response"]))
    else:
        typer.echo("No saved final response. Workspace edits may exist; inspect before new work.")
    show_token_refusals(record)
    show_provider_observations(record)


def token_refusal_text(event: object) -> str:
    """Render a supported recorded comparison, never calculate a new budget."""
    if not isinstance(event, dict):
        return "unrecorded or unsupported"
    stages = {"pre_request_stop": "estimate", "post_response_stop": "reported_prompt_lower_bound"}
    block = event.get("request_block")
    if block is None:
        return "unrecorded"
    if (
        not isinstance(block, dict)
        or block.get("format") != "request-budget-block-v1"
        or event.get("kind") not in ("pre_request_stop", "post_response_stop")
        or block.get("basis") != stages[event["kind"]]
        or block.get("budget") not in ("total", "context")
    ):
        return "unrecorded or unsupported"
    fields = ("limit_tokens", "available_tokens", "prompt_tokens", "minimum_output_tokens")
    if any(type(block.get(key)) is not int or abs(block[key]) > 2**53 - 1 for key in fields):
        return "unrecorded or unsupported"
    limit, available, prompt, minimum = (block[key] for key in fields)
    if (
        limit <= 0
        or prompt < 0
        or minimum < 0
        or available > limit
        or (block["budget"] == "context" and available != limit)
        or prompt + minimum <= available
    ):
        return "unrecorded or unsupported"
    stage = "Before request" if event["kind"] == "pre_request_stop" else "After response"
    resource = "total tokens" if block["budget"] == "total" else "context window"
    basis = "estimated prompt" if block["basis"] == "estimate" else "reported prompt lower bound"
    return (
        f"{stage}: {resource}; limit={limit}; available before prompt={available}; "
        f"{basis}={prompt}; minimum output={minimum}."
    )


def show_token_refusals(record: dict) -> None:
    evidence = record.get("budget_evidence")
    evidence = evidence if isinstance(evidence, dict) else {}
    events = evidence.get("events")
    events = events if isinstance(events, list) else []
    rows = [
        event
        for event in events[:100]
        if isinstance(event, dict)
        and event.get("kind") in ("pre_request_stop", "post_response_stop")
    ]
    typer.echo("Next-request token refusals (saved review only):")
    truncated = evidence.get("events_truncated")
    coverage = "yes" if truncated is True else "no" if truncated is False else "unknown"
    typer.echo(f"  prefix_truncated={coverage}")
    for event in rows:
        typer.echo(f"  {token_refusal_text(event)}")
    if not rows:
        typer.echo("  unrecorded (no token-refusal event in the displayed prefix)")
    if truncated is True or len(events) > 100:
        typer.echo("  Saved/displayed prefix truncated; later refusals may be absent.")
    typer.echo(
        "  Recorded gate values, not next-request usage, output allowances, completion, budget "
        "compliance or permission to continue. Context availability is window capacity; total "
        "availability is remaining turn tokens. Missing details stay unknown."
    )


def provider_observation_text(observation: object) -> str:
    """Format allowlisted saved metadata only; missing/unsupported values stay unknown."""
    if not isinstance(observation, dict):
        return "unrecorded"

    def category(name: str, allowed: tuple[str, ...]) -> str:
        value = observation.get(name)
        return value if isinstance(value, str) and value in allowed else "unknown"

    duration = observation.get("duration_ms")
    valid_duration = (type(duration) is int and 0 <= duration <= 2**53 - 1) or (
        type(duration) is float and math.isfinite(duration) and duration >= 0
    )
    duration_text = f"{duration:.1f}ms" if valid_duration else "unknown"
    empty = observation.get("content_empty")
    empty_text = "yes" if empty is True else "no" if empty is False else "unknown"
    count = observation.get("tool_call_count")
    count_text = str(count) if type(count) is int and 0 <= count <= 2**53 - 1 else "unknown"
    usage_states = ("absent", "null", "present")
    reasons = ("absent", "null", "stop", "length", "other")
    return (
        f"HTTP={duration_text} "
        f"native_usage={category('prompt_usage_field', usage_states)}/"
        f"{category('completion_usage_field', usage_states)} "
        f"native_terminal={category('terminal_reason', reasons)} "
        f"zero_length_content={empty_text} tool_calls={count_text}"
    )


def show_provider_observations(record: dict) -> None:
    evidence = record.get("budget_evidence")
    evidence = evidence if isinstance(evidence, dict) else {}
    events = evidence.get("events")
    events = events if isinstance(events, list) else []
    rows = [
        event
        for event in events[:100]
        if isinstance(event, dict) and event.get("kind") in ("response", "request_failure")
    ]
    typer.echo("Provider call observations (saved review only):")
    count = evidence.get("observed_events")
    observed = str(count) if type(count) is int and 0 <= count <= 2**53 - 1 else "unknown"
    truncated = evidence.get("events_truncated")
    coverage = "yes" if truncated is True else "no" if truncated is False else "unknown"
    typer.echo(
        f"  saved_events={min(len(events), 100)} observed_events={observed} "
        f"prefix_truncated={coverage}"
    )
    for event in rows:
        iteration = event.get("iteration")
        request = (
            str(iteration + 1)
            if type(iteration) is int and 0 <= iteration < 2**53 - 1
            else "unknown"
        )
        typer.echo(
            f"  request={request} {event['kind']}: "
            f"{provider_observation_text(event.get('call_observation'))}"
        )
    failure = record.get("provider_failure")
    fallback = failure.get("call_observation") if isinstance(failure, dict) else None
    has_failure = any(
        event["kind"] == "request_failure" and isinstance(event.get("call_observation"), dict)
        for event in rows
    )
    if isinstance(fallback, dict) and not has_failure:
        typer.echo(f"  final failure (separate record): {provider_observation_text(fallback)}")
    elif not rows:
        typer.echo("  unrecorded")
    if truncated is True or len(events) > 100:
        typer.echo("  Saved/displayed prefix truncated; later observations may be absent.")
    typer.echo(
        "  HTTP adapter timing excludes parsing; not pure inference, first-byte timing or a hard "
        "deadline. Native field presence is not valid usage or budget compliance. Missing metadata "
        "stays unknown; observations do not establish backend cause, completion "
        "or resume permission."
    )


def show_tool_policy(value: object) -> None:
    """Render captured policy without interpreting missing or malformed legacy evidence."""
    if value is True:
        typer.echo(
            "saved_tool_policy=inspection_only (model file inspection and recall; "
            "no commands, file edits or memory writes)"
        )
    elif value is False:
        typer.echo("saved_tool_policy=standard")
    else:
        typer.echo("saved_tool_policy=unrecorded_or_unsupported")
    typer.echo("Historical tool policy only; not host isolation or permission to continue.")


@app.command()
def memory(
    base_url: str = typer.Option("http://localhost:8000", "--base-url"),
    user_id: str = typer.Option("cli-user", "--user-id"),
    limit: int = typer.Option(20, "--limit", min=1, max=50),
    before_id: int | None = typer.Option(None, "--before-id", min=1),
    namespace: str = typer.Option("all", "--namespace", help="all, global or workspace"),
    workspace_root: str | None = typer.Option(None, "--workspace-root"),
    raw: bool = typer.Option(False, "--json"),
) -> None:
    """Inspect bounded user-memory previews; never submits a model turn."""
    if namespace not in {"all", "global", "workspace"}:
        raise typer.BadParameter("--namespace must be all, global or workspace.")
    if (namespace == "workspace") != (workspace_root is not None):
        raise typer.BadParameter("--workspace-root is required only with --namespace workspace.")
    try:
        page = AgentClient(base_url).memory(
            user_id,
            limit=limit,
            before_id=before_id,
            namespace=namespace,
            workspace_root=workspace_root,
        )
    except Exception as exc:
        typer.echo(f"Memory lookup failed ({type(exc).__name__}).", err=True)
        raise typer.Exit(code=1) from exc
    if raw:
        typer.echo(json.dumps(page, indent=2))
        return
    typer.echo(f"Namespace: {namespace}; workspace={json.dumps(workspace_root)}")
    for note in page["notes"]:
        typer.echo(
            f"id={note['id']} workspace={json.dumps(note.get('workspace_root'))} "
            f"bytes={note['fact_bytes']} truncated={note['preview_truncated']} "
            f"sha256={note['fact_sha256']}"
        )
        # Quote previews to prevent remembered control characters from driving a terminal.
        typer.echo(json.dumps(note["preview"]))
        typer.echo(
            f"created={json.dumps(note['created_at'])} "
            f"updated={json.dumps(note.get('updated_at'))} "
            f"source_turn={json.dumps(note.get('source_turn_id'))}"
        )
    if not page["notes"]:
        typer.echo("No remembered notes found.")
    if page.get("next_before_id") is not None:
        typer.echo(
            f"Next page: --before-id {page['next_before_id']} "
            "(keep the same namespace/root filters)"
        )
    typer.echo(_terminal_record(page["scope_note"]))


@app.command()
def memory_scope(
    fact_id: int = typer.Argument(..., min=1),
    expected_sha256: str = typer.Option(..., "--expected-sha256"),
    from_global: bool = typer.Option(False, "--from-global"),
    from_workspace: str | None = typer.Option(None, "--from-workspace"),
    to_global: bool = typer.Option(False, "--to-global"),
    to_workspace: str | None = typer.Option(None, "--to-workspace"),
    base_url: str = typer.Option("http://localhost:8000", "--base-url"),
    user_id: str = typer.Option("cli-user", "--user-id"),
) -> None:
    """Reclassify one reviewed note; select explicit source and destination scopes."""
    if re.fullmatch(r"[0-9a-f]{64}", expected_sha256) is None:
        raise typer.BadParameter("Use the 64-character lowercase hash from memory inspection.")
    if from_global == (from_workspace is not None):
        raise typer.BadParameter("Choose exactly one of --from-global or --from-workspace.")
    if to_global == (to_workspace is not None):
        raise typer.BadParameter("Choose exactly one of --to-global or --to-workspace.")
    try:
        record = AgentClient(base_url).reclassify_memory(
            user_id, fact_id, expected_sha256, from_workspace, to_workspace
        )
    except Exception as exc:
        typer.echo(
            f"Memory reclassification failed ({type(exc).__name__}). Outcome may be unknown; "
            "inspect memory before retrying. No automatic retry.",
            err=True,
        )
        raise typer.Exit(code=1) from exc
    typer.echo(
        f"Memory note {fact_id} scope={json.dumps(record['note']['workspace_root'])}. "
        f"{_terminal_record(record['scope_note'])}"
    )


@app.command()
def memory_note(
    fact_id: int = typer.Argument(..., min=1),
    base_url: str = typer.Option("http://localhost:8000", "--base-url"),
    user_id: str = typer.Option("cli-user", "--user-id"),
    raw: bool = typer.Option(False, "--json"),
) -> None:
    """Inspect one complete note up to 4,096 UTF-8 bytes, without submitting work."""
    try:
        record = AgentClient(base_url).memory_note(user_id, fact_id)
    except Exception as exc:
        typer.echo(
            f"Memory detail lookup failed ({type(exc).__name__}). "
            "Use memory for bounded previews, including oversized legacy notes. "
            "No automatic retry.",
            err=True,
        )
        raise typer.Exit(code=1) from exc
    if raw:
        typer.echo(json.dumps(record, indent=2))
        return
    note = record["note"]
    typer.echo(
        f"id={note['id']} workspace={json.dumps(note.get('workspace_root'))} "
        f"bytes={note['fact_bytes']} sha256={note['fact_sha256']}"
    )
    typer.echo(json.dumps(record["text"]))
    typer.echo(
        f"created={json.dumps(note['created_at'])} "
        f"updated={json.dumps(note.get('updated_at'))} "
        f"source_turn={json.dumps(note.get('source_turn_id'))}"
    )
    typer.echo(_terminal_record(record["scope_note"]))


@app.command()
def memory_delete(
    fact_id: int = typer.Argument(..., min=1),
    expected_sha256: str = typer.Option(..., "--expected-sha256"),
    base_url: str = typer.Option("http://localhost:8000", "--base-url"),
    user_id: str = typer.Option("cli-user", "--user-id"),
) -> None:
    """Delete a whole note using its reviewed full-content hash, even if preview is truncated."""
    if re.fullmatch(r"[0-9a-f]{64}", expected_sha256) is None:
        raise typer.BadParameter("Use the 64-character lowercase hash from memory inspection.")
    try:
        record = AgentClient(base_url).delete_memory(user_id, fact_id, expected_sha256)
    except Exception as exc:
        typer.echo(
            f"Memory deletion failed ({type(exc).__name__}). Outcome may be unknown; "
            "inspect memory before retrying. No automatic retry.",
            err=True,
        )
        raise typer.Exit(code=1) from exc
    typer.echo(f"Deleted memory note {record['fact_id']}. {_terminal_record(record['scope_note'])}")


@app.command()
def memory_correct(
    fact_id: int = typer.Argument(..., min=1),
    replacement: str | None = typer.Argument(None),
    replacement_file: Path | None = typer.Option(None, "--replacement-file"),
    expected_sha256: str = typer.Option(..., "--expected-sha256"),
    base_url: str = typer.Option("http://localhost:8000", "--base-url"),
    user_id: str = typer.Option("cli-user", "--user-id"),
) -> None:
    """Replace a whole reviewed note; server enforces UTF-8 size/conflict guards."""
    if re.fullmatch(r"[0-9a-f]{64}", expected_sha256) is None:
        raise typer.BadParameter("Use the 64-character lowercase hash from memory inspection.")
    if (replacement is None) == (replacement_file is None):
        raise typer.BadParameter("Supply exactly one replacement argument or --replacement-file.")
    if replacement_file is not None:
        try:
            fd = os.open(replacement_file, os.O_RDONLY | os.O_NONBLOCK)
            with os.fdopen(fd, "rb") as source:
                if not stat.S_ISREG(os.fstat(source.fileno()).st_mode):
                    raise ValueError("Replacement input must be a regular file.")
                raw = source.read(8193)
            if len(raw) > 8192:
                raise ValueError("Replacement file exceeds 8,192 bytes.")
            replacement = raw.decode("utf-8")
        except (OSError, UnicodeError, ValueError) as exc:
            raise typer.BadParameter(
                "Cannot read replacement file: use a regular UTF-8 file of at most 8,192 bytes."
            ) from exc
    assert replacement is not None
    try:
        record = AgentClient(base_url).correct_memory(
            user_id, fact_id, expected_sha256, replacement
        )
    except Exception as exc:
        typer.echo(
            f"Memory correction failed ({type(exc).__name__}). Outcome may be unknown; "
            "inspect memory before retrying. No automatic retry.",
            err=True,
        )
        raise typer.Exit(code=1) from exc
    typer.echo(
        f"Corrected memory note {record['note']['id']}. {_terminal_record(record['scope_note'])}"
    )


@app.command()
def runs(
    base_url: str = typer.Option("http://localhost:8000", "--base-url"),
    user_id: str = typer.Option("cli-user", "--user-id"),
    session_id: str | None = typer.Option(None, "--session-id"),
    request_id: str | None = typer.Option(None, "--request-id"),
    limit: int = typer.Option(50, "--limit", min=1, max=100),
    offset: int = typer.Option(0, "--offset", min=0),
) -> None:
    """List saved run identities; this never submits work or resumes a session."""
    try:
        records = AgentClient(base_url).runs(
            user_id, session_id=session_id, request_id=request_id, limit=limit, offset=offset
        )
    except Exception as exc:
        typer.echo(f"Run lookup failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    for record in records:
        record = _terminal_record(record)
        response = record.get("response") or {}
        typer.echo(
            f"{record['run_id']} {record['status']} "
            f"completion={response.get('completion_status', 'unknown')} "
            f"checks={response.get('verification_status', 'unknown')} "
            f"request_id={record['request']['request_id']} "
            f"session={record['request']['session_id']}"
        )
    if not records:
        typer.echo("No saved runs found.")


@app.command()
def run(
    run_id: str = typer.Argument(...),
    base_url: str = typer.Option("http://localhost:8000", "--base-url"),
    user_id: str = typer.Option("cli-user", "--user-id"),
    raw: bool = typer.Option(False, "--json", help="Print the complete saved record."),
) -> None:
    """Inspect a saved run and bounded review evidence without executing tools."""
    try:
        record = AgentClient(base_url).run(user_id, run_id)
    except Exception as exc:
        typer.echo(f"Run lookup failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    if raw:
        typer.echo(json.dumps(record, indent=2))
    else:
        show_run(record)


@app.command()
def recovery_review(
    run_id: str = typer.Argument(...),
    base_url: str = typer.Option("http://localhost:8000", "--base-url"),
    user_id: str = typer.Option("cli-user", "--user-id"),
    raw: bool = typer.Option(False, "--json", help="Print the bounded server packet."),
) -> None:
    """Inspect saved recovery evidence; never starts or continues execution."""
    try:
        review = AgentClient(base_url).recovery_review(user_id, run_id)
    except Exception as exc:
        typer.echo(
            f"Recovery review unavailable ({type(exc).__name__}). No automatic retry.", err=True
        )
        raise typer.Exit(code=1) from exc
    if raw:
        typer.echo(json.dumps(review, indent=2))
        return

    _show_recovery_review(review)


def _show_recovery_review(review: dict[str, Any]) -> None:
    # JSON-escape every saved value so repository/model text cannot control the terminal.
    def value(name: str) -> str:
        item = review.get(name)
        return "unknown" if item is None else json.dumps(item)

    typer.echo(f"recovery_review run_id={value('run_id')} status={value('run_status')}")
    typer.echo(
        f"completion={value('completion_status')} checks={value('verification_status')} "
        f"workspace={value('workspace_status')}"
    )
    typer.echo(f"final_response_available={value('final_response_available')}")
    typer.echo("Saved evidence only; no command, inference or continuation was started.")
    typer.echo(f"source_record_sha256={value('source_record_sha256')}")
    for name in ("objective", "run_error", "completion_reason", "workspace_reason"):
        if review.get(name) is not None:
            typer.echo(f"{name}={value(name)}")
    for label, items, count, omitted in (
        ("check", "unresolved_checks", "unresolved_check_count", "omitted_unresolved_checks"),
        ("action", "recent_actions", "action_count", "omitted_actions"),
        ("diff", "diffs", "diff_count", "omitted_diffs"),
    ):
        typer.echo(
            f"{label}_count={value(count)} selected={len(review[items])} omitted={value(omitted)}"
        )
        for row in review[items]:
            typer.echo(f"{label}={json.dumps(row)}")
    typer.echo("Excerpt truncation and omitted items require inspection of the original saved run.")
    typer.echo("Returned tools are not proof of success; saved diffs do not attest current files.")
    typer.echo(value("scope_note"))


def _read_recovery_selection(selection_file: Path, *, max_bytes: int = 8192) -> dict[str, Any]:
    fd = os.open(selection_file, os.O_RDONLY | os.O_NONBLOCK | getattr(os, "O_NOFOLLOW", 0))
    with os.fdopen(fd, "rb") as source:
        if not stat.S_ISREG(os.fstat(source.fileno()).st_mode):
            raise ValueError("Selection input must be a regular file")
        content = source.read(max_bytes + 1)
    if len(content) > max_bytes:
        raise ValueError(f"Selection input exceeds {max_bytes} bytes")

    def unique_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("Duplicate JSON selection key")
            result[key] = value
        return result

    def invalid_constant(_value: str) -> None:
        raise ValueError("Non-finite constants are not valid JSON")

    selection = json.loads(
        content.decode("utf-8"), object_pairs_hook=unique_keys, parse_constant=invalid_constant
    )
    if not isinstance(selection, dict):
        raise ValueError("Selection must be a JSON object")
    return selection


@app.command()
def recovery_context(
    run_id: str = typer.Argument(...),
    selection_file: Path = typer.Option(
        ..., "--selection-file", help="Explicit UTF-8 JSON selections."
    ),
    base_url: str = typer.Option("http://localhost:8000", "--base-url"),
    user_id: str = typer.Option("cli-user", "--user-id"),
    raw: bool = typer.Option(False, "--json", help="Print the bounded historical preview."),
) -> None:
    """Preview selected saved recovery context; never submits continuation."""
    try:
        selection = _read_recovery_selection(selection_file)
        preview = AgentClient(base_url).recovery_context(user_id, run_id, selection)
    except Exception as exc:
        typer.echo(
            f"Recovery context unavailable ({type(exc).__name__}). Review saved hashes/ranges; "
            "no continuation was submitted. No automatic retry.",
            err=True,
        )
        raise typer.Exit(code=1) from exc
    if raw:
        typer.echo(json.dumps(preview, indent=2))
        return
    _show_recovery_review(preview["review"])
    typer.echo("Historical context preview only; execution_supported=false.")
    typer.echo(
        f"selected_source_bytes={preview['selected_source_bytes']} spans={len(preview['spans'])}"
    )
    typer.echo(f"evidence_sha256={json.dumps(preview['evidence_sha256'])}")
    for span in preview["spans"]:
        typer.echo(f"saved_span={json.dumps(span)}")
    typer.echo(json.dumps(preview["scope_note"]))


@app.command()
def recovery_draft(
    run_id: str = typer.Argument(...),
    selection_file: Path = typer.Option(..., "--selection-file"),
    message: str = typer.Option(..., "--message", help="Proposed next input; review only."),
    provider: str | None = typer.Option(None, "--provider"),
    base_url: str = typer.Option("http://localhost:8000", "--base-url"),
    user_id: str = typer.Option("cli-user", "--user-id"),
    raw: bool = typer.Option(False, "--json"),
) -> None:
    """Review prospective recovery inputs and estimates; never starts work."""
    try:
        selection = _read_recovery_selection(selection_file)
        draft = AgentClient(base_url).recovery_draft(
            user_id, run_id, selection, message, provider=provider
        )
    except Exception as exc:
        typer.echo(
            f"Recovery draft unavailable ({type(exc).__name__}). No continuation was submitted. "
            "Review source/current settings before another explicit request. No automatic retry.",
            err=True,
        )
        raise typer.Exit(code=1) from exc
    if raw:
        typer.echo(json.dumps(draft, indent=2))
        return
    typer.echo(f"prospective_recovery_draft run_id={json.dumps(draft['run_id'])}")
    evidence_message = draft["messages"][draft["evidence_message_index"]]["content"]
    source_review = json.loads(evidence_message.split("\n", 1)[1])["review"]
    typer.echo(
        f"source_completion={json.dumps(source_review['completion_status'])} "
        f"source_checks={json.dumps(source_review['verification_status'])} "
        f"source_run_status={json.dumps(source_review['run_status'])}"
    )

    typer.echo(
        "Review only; execution_supported=false. Estimated fit does not authorize execution."
    )
    typer.echo(
        "Budget scope: hypothetical-new-turn; no source allowance reset, transfer or allocation."
    )
    for name in (
        "provider",
        "context",
        "configuration",
        "repository_instructions",
        "source_message_count",
        "retained_user_message_count",
        "omitted_nonuser_message_count",
        "evidence_message_index",
        "refreshed_full_history_estimated_tokens",
        "source_record_sha256",
        "source_archive_sha256",
        "recovery_evidence_sha256",
        "messages_sha256",
        "tool_specs_sha256",
    ):
        typer.echo(f"{name}={json.dumps(draft[name])}")
    typer.echo("Current unanchored estimates are not measured provider tokens or savings.")
    for i, item in enumerate(draft["messages"]):
        typer.echo(f"message[{i}]={json.dumps(item)}")
    typer.echo(json.dumps(draft["scope_note"]))


@app.command()
def recover_run(
    run_id: str = typer.Argument(..., help="Original saved run; a new fork is submitted."),
    approval_file: Path = typer.Option(
        ..., "--approval-file", help="Reviewed pins, spans and message JSON; no acknowledgments."
    ),
    request_id: str = typer.Option(
        ..., "--request-id", help="Stable key for exactly this request."
    ),
    acknowledge_uncaptured_state: bool = typer.Option(False, "--acknowledge-uncaptured-state"),
    acknowledge_omitted_context: bool = typer.Option(False, "--acknowledge-omitted-context"),
    acknowledge_new_turn_budget: bool = typer.Option(False, "--acknowledge-new-turn-budget"),
    provider: str | None = typer.Option(None, "--provider"),
    base_url: str = typer.Option("http://localhost:8000", "--base-url"),
    user_id: str = typer.Option("cli-user", "--user-id"),
    raw: bool = typer.Option(False, "--json"),
) -> None:
    """Submit one approved recovery turn. No automatic retry, polling or draft refresh."""
    if not all(
        (acknowledge_uncaptured_state, acknowledge_omitted_context, acknowledge_new_turn_budget)
    ):
        typer.echo(
            "All three --acknowledge-* flags are required: uncaptured workspace/backend state, "
            "omitted assistant/tool context, and a separate new configured turn budget. "
            "Captures are scoped; external writers can race checks. Review the full draft first.",
            err=True,
        )
        raise typer.Exit(code=2)
    try:
        approval = _read_recovery_selection(approval_file, max_bytes=65536)
        record = AgentClient(base_url).recover_run(
            user_id,
            run_id,
            approval,
            request_id,
            acknowledge_uncaptured_state=acknowledge_uncaptured_state,
            acknowledge_omitted_context=acknowledge_omitted_context,
            acknowledge_new_turn_budget=acknowledge_new_turn_budget,
            provider=provider,
        )
    except Exception as exc:
        typer.echo(
            f"Recovery submission unavailable ({type(exc).__name__}); "
            f"request_id={json.dumps(request_id)}. "
            "If submitted, its outcome may be unknown. Inspect runs with this key before an "
            "explicit retry using the same approval, provider and key. No automatic retry.",
            err=True,
        )
        raise typer.Exit(code=1) from exc
    if raw:
        typer.echo(json.dumps(record, indent=2))
        return
    response = record.get("response") or {}
    completion = response.get("completion_status", "unknown")
    checks = response.get("verification_status", "unknown")
    typer.echo(f"completion={json.dumps(completion)} checks={json.dumps(checks)}")
    for name, value in (
        ("run_id", record["run_id"]),
        ("status", record["status"]),
        ("fork_session_id", record["request"]["session_id"]),
        ("request_id", request_id),
        ("source_run_id", run_id),
    ):
        typer.echo(f"{name}={json.dumps(value)}")
    typer.echo(
        "Recovery intent recorded; inspect the saved run. "
        "Submission does not prove completion or passed guards."
    )
    typer.echo(
        "Separate configured turn budget; no source allowance transfer. "
        "Fork remains limited to one turn."
    )


@app.command()
def tool_progress(
    run_id: str = typer.Argument(...),
    base_url: str = typer.Option("http://localhost:8000", "--base-url"),
    user_id: str = typer.Option("cli-user", "--user-id"),
    raw: bool = typer.Option(False, "--json", help="Print the bounded metadata journal."),
) -> None:
    """Inspect saved tool progress; never replays tools or continues a session."""
    try:
        progress = AgentClient(base_url).tool_progress(user_id, run_id)
    except Exception as exc:
        typer.echo(f"Tool progress lookup failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    if raw:
        typer.echo(json.dumps(progress, indent=2))
        return
    progress = _terminal_record(progress)
    typer.echo(
        f"run={progress['run_id']} coverage={progress['coverage']} "
        f"observed_events={progress['observed_events']}"
    )
    for event in progress["events"]:
        typer.echo(
            f"{event['sequence']}: {event['type']} {event['tool']} "
            f"error_observed={event.get('error_observed')} "
            f"latency_ms={event.get('latency_ms')} at={event['observed_at']}"
        )
    if progress["events_truncated"]:
        typer.echo("Saved event prefix truncated; count includes later observed events.")
    typer.echo(progress["scope_note"])


def show_checkpoint(record: dict[str, Any]) -> None:
    record = _terminal_record(record)
    typer.echo(
        f"checkpoint={record['checkpoint_id']} session={record['session_id']} "
        f"files={record['file_count']} bytes={record['byte_count']} "
        f"restore_supported={record.get('restore_supported', 'unknown')}"
    )
    typer.echo(f"root={record['root']} captured_at={record['captured_at']}")
    typer.echo(
        record.get("scope_note", "Checkpoint scope unavailable; do not infer restore support.")
    )


@app.command()
def continue_session(
    session_id: str = typer.Argument(..., help="Source saved session; it stays read-only."),
    message: str = typer.Argument(..., help="New bounded coding request."),
    expected_turn_id: str = typer.Option(..., "--expected-turn-id"),
    request_id: str = typer.Option(..., "--request-id", help="Stable key for this exact request."),
    acknowledge_uncaptured_state: bool = typer.Option(
        False,
        "--acknowledge-uncaptured-state",
        help="Accept excluded files, external writers and unrecorded backend/tool state risks.",
    ),
    provider: str | None = typer.Option(None, "--provider"),
    base_url: str = typer.Option("http://localhost:8000", "--base-url"),
    user_id: str = typer.Option("cli-user", "--user-id"),
    raw: bool = typer.Option(False, "--json"),
) -> None:
    """Explicitly fork saved history and submit one guarded turn; never polls or retries."""
    if not acknowledge_uncaptured_state:
        typer.echo(
            "Explicit --acknowledge-uncaptured-state is required. Captures exclude .env, "
            "ignored paths, directory/ownership metadata and backend/tool state. "
            "Checks do not isolate external writers or prove model context fit.",
            err=True,
        )
        raise typer.Exit(code=2)
    try:
        record = AgentClient(base_url).continue_session(
            user_id, session_id, expected_turn_id, message, request_id, provider=provider
        )
    except Exception as exc:
        typer.echo(
            f"Continuation request failed ({type(exc).__name__}); request_id={request_id}. "
            "Submission outcome may be unknown. Inspect runs with this key before an explicit "
            "retry of the same continuation input. No automatic retry was made.",
            err=True,
        )
        raise typer.Exit(code=1) from exc
    if raw:
        typer.echo(json.dumps(record, indent=2))
    else:
        show_run(record)
        typer.echo(
            "Submitted fork; inspect run status before further work. Source remains read-only."
        )


@app.command()
def checkpoint_span(
    session_id: str = typer.Argument(...),
    checkpoint_id: str = typer.Argument(...),
    path: str = typer.Option(..., "--path"),
    expected_sha256: str = typer.Option(..., "--expected-sha256"),
    start_line: int = typer.Option(..., "--start-line", min=1, max=1_048_576),
    end_line: int = typer.Option(..., "--end-line", min=1, max=1_048_576),
    base_url: str = typer.Option("http://localhost:8000", "--base-url"),
    user_id: str = typer.Option("cli-user", "--user-id"),
    raw: bool = typer.Option(False, "--json", help="Print the bounded saved-source response."),
) -> None:
    """Read an explicit historical checkpoint span; never reads or restores current files."""
    try:
        span = AgentClient(base_url).checkpoint_span(
            user_id,
            session_id,
            checkpoint_id,
            path=path,
            expected_sha256=expected_sha256,
            start_line=start_line,
            end_line=end_line,
        )
    except Exception as exc:
        typer.echo(
            f"Checkpoint span unavailable ({type(exc).__name__}). "
            "Review checkpoint metadata, hash and range. No automatic retry.",
            err=True,
        )
        raise typer.Exit(code=1) from exc
    if raw:
        typer.echo(json.dumps(span, indent=2))
        return

    # All saved/input values are JSON-escaped; source text cannot control the terminal.
    def value(name: str) -> str:
        return json.dumps(span[name])

    typer.echo(
        f"saved_checkpoint_span session={value('session_id')} "
        f"checkpoint={value('checkpoint_id')} kind={value('checkpoint_kind')}"
    )
    typer.echo("Historical source only; no current-file read, capture, inference or execution.")
    typer.echo(
        f"path={value('path')} lines={span['start_line']}..{span['end_line']} "
        f"total_lines={span['total_lines']} has_more={value('has_more')}"
    )
    typer.echo(
        f"selected_bytes={span['selected_bytes']} file_bytes={span['file_bytes']} "
        f"saved_mode={span['mode']:04o}"
    )
    for name in (
        "file_sha256",
        "content_sha256",
        "checkpoint_record_sha256",
        "content",
        "scope_note",
    ):
        typer.echo(f"{name}={value(name)}")


@app.command()
def checkpoint_create(
    session_id: str = typer.Argument(...),
    base_url: str = typer.Option("http://localhost:8000", "--base-url"),
    user_id: str = typer.Option("cli-user", "--user-id"),
    raw: bool = typer.Option(False, "--json", help="Print saved checkpoint metadata only."),
) -> None:
    """Save current eligible source bytes in server-local SQLite; never restores files."""
    try:
        record = AgentClient(base_url).create_checkpoint(user_id, session_id)
    except Exception as exc:
        typer.echo(
            f"Checkpoint capture request failed ({type(exc).__name__}). "
            "Outcome may be unknown; inspect checkpoint history before explicitly retrying. "
            "No automatic retry was made.",
            err=True,
        )
        raise typer.Exit(code=1) from exc
    if raw:
        typer.echo(json.dumps(record, indent=2))
    else:
        show_checkpoint(record)


@app.command()
def checkpoints(
    session_id: str = typer.Argument(...),
    base_url: str = typer.Option("http://localhost:8000", "--base-url"),
    user_id: str = typer.Option("cli-user", "--user-id"),
    limit: int = typer.Option(50, "--limit", min=1, max=100),
    offset: int = typer.Option(0, "--offset", min=0),
    raw: bool = typer.Option(False, "--json"),
) -> None:
    """Read a page of checkpoint metadata; never submits a capture or coding turn."""
    try:
        records = AgentClient(base_url).checkpoints(user_id, session_id, limit=limit, offset=offset)
    except Exception as exc:
        typer.echo(f"Checkpoint lookup failed ({type(exc).__name__}).", err=True)
        raise typer.Exit(code=1) from exc
    if raw:
        typer.echo(json.dumps(records, indent=2))
    else:
        for record in records:
            show_checkpoint(record)
        if not records:
            typer.echo("No saved checkpoints in this page.")


@app.command()
def checkpoint(
    session_id: str = typer.Argument(...),
    checkpoint_id: str = typer.Argument(...),
    base_url: str = typer.Option("http://localhost:8000", "--base-url"),
    user_id: str = typer.Option("cli-user", "--user-id"),
    raw: bool = typer.Option(False, "--json", help="Print the full metadata manifest, not source."),
) -> None:
    """Read saved checkpoint metadata after restart; no resume or restore permission."""
    try:
        record = AgentClient(base_url).checkpoint(user_id, session_id, checkpoint_id)
    except Exception as exc:
        typer.echo(f"Checkpoint lookup failed ({type(exc).__name__}).", err=True)
        raise typer.Exit(code=1) from exc
    if raw:
        typer.echo(json.dumps(record, indent=2))
    else:
        show_checkpoint(record)


@app.command()
def check_suggestions(
    session_id: str = typer.Argument(...),
    base_url: str = typer.Option("http://localhost:8000", "--base-url"),
    user_id: str = typer.Option("cli-user", "--user-id"),
    raw: bool = typer.Option(False, "--json"),
) -> None:
    """Inspect static project-check hints; never runs or configures a command."""
    try:
        review = AgentClient(base_url).check_suggestions(user_id, session_id)
    except Exception as exc:
        typer.echo(
            f"Check suggestions unavailable ({type(exc).__name__}). No automatic retry.", err=True
        )
        raise typer.Exit(code=1) from exc
    if raw:
        typer.echo(json.dumps(review, indent=2))
        return
    typer.echo(f"check_suggestions={review['status']} (read-only static hints)")
    typer.echo("No command ran and no configuration changed. Inspect setup before execution.")
    for suggestion in review["suggestions"]:
        typer.echo(f"argv={json.dumps(suggestion['argv'])}")
        typer.echo(f"evidence={json.dumps(suggestion['evidence'])}")
    if not review["suggestions"]:
        typer.echo("No suggestions returned within the supported root-manifest scope.")
    for issue in review["issues"]:
        typer.echo(f"issue={json.dumps(issue['path'])}: {json.dumps(issue['code'])}")
    if review.get("reason"):
        typer.echo(json.dumps(review["reason"]))
    typer.echo(json.dumps(review["scope_note"]))


@app.command()
def workspace_review(
    session_id: str = typer.Argument(...),
    base_url: str = typer.Option("http://localhost:8000", "--base-url"),
    user_id: str = typer.Option("cli-user", "--user-id"),
    max_paths: int = typer.Option(100, "--max-paths", min=1, max=1000),
) -> None:
    """Compare the current workspace to its saved final baseline; never resumes work."""
    try:
        review = AgentClient(base_url).workspace_review(user_id, session_id, max_paths=max_paths)
    except Exception as exc:
        typer.echo(f"Workspace review failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    review = _terminal_record(review)
    typer.echo(f"workspace={review['status']} baseline_turn={review.get('turn_id')}")
    for kind in ("added", "modified", "deleted"):
        typer.echo(f"{kind}: {review.get(kind, [])} (total {review.get(kind + '_count', 0)})")
    if review.get("paths_truncated"):
        typer.echo("Path list truncated; counts cover the full comparison.")
    if review.get("reason"):
        typer.echo(review["reason"])
    show_ignored_entries(review.get("ignored_entries"))
    typer.echo(f"Regular-file mode coverage: {review.get('mode_coverage', 'not_recorded')}")
    typer.echo(f"Excluded patterns: {review.get('excluded_patterns', [])}")
    typer.echo(review.get("scope_note", "Read-only review, not permission to resume or revert."))


@app.command()
def transcript_review(
    session_id: str = typer.Argument(...),
    base_url: str = typer.Option("http://localhost:8000", "--base-url"),
    user_id: str = typer.Option("cli-user", "--user-id"),
    max_issues: int = typer.Option(100, "--max-issues", min=1, max=1000),
) -> None:
    """Inspect saved transcript structure without repairing or continuing work."""
    try:
        review = AgentClient(base_url).transcript_review(user_id, session_id, max_issues=max_issues)
    except Exception as exc:
        typer.echo(f"Transcript review failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    review = _terminal_record(review)
    typer.echo(
        f"transcript={review['status']} messages={review['message_count']} "
        f"issues={review['issue_count']}"
    )
    for issue in review.get("issues", []):
        typer.echo(f"message[{issue['message_index']}]: {issue['code']}")
    if review.get("issues_truncated"):
        typer.echo("Issue list truncated; count covers the full transcript.")
    typer.echo(review["scope_note"])


@app.command()
def configuration_review(
    session_id: str = typer.Argument(...),
    base_url: str = typer.Option("http://localhost:8000", "--base-url"),
    user_id: str = typer.Option("cli-user", "--user-id"),
    provider: str | None = typer.Option(None, "--provider"),
    message: str = typer.Option("", "--message", help="Proposed input for estimation only."),
) -> None:
    """Review saved configuration and estimated context without starting work."""
    try:
        review = AgentClient(base_url).configuration_review(
            user_id, session_id, provider=provider, message=message
        )
    except Exception as exc:
        typer.echo(
            f"Configuration review unavailable ({type(exc).__name__}). No automatic retry.",
            err=True,
        )
        raise typer.Exit(code=1) from exc
    review = _terminal_record(review)
    typer.echo(f"review={review['status']} provider={review.get('provider')}")
    show_profile_selection(review.get("current_model_profile"))
    show_repository_instructions(review.get("repository_instructions"))
    if review.get("reason"):
        typer.echo(review["reason"])
    if review.get("configuration"):
        config = review["configuration"]
        typer.echo(f"configuration={config['status']}")
        typer.echo(
            f"changed_fields={config['changed_fields']} unknown_fields={config['unknown_fields']}"
        )
        if config.get("reason"):
            typer.echo(config["reason"])
    if review.get("transcript"):
        typer.echo(f"transcript={review['transcript']['status']}")
    if review.get("context"):
        context = review["context"]
        typer.echo(
            f"context={context['status']} "
            f"estimated_prompt_tokens={context['estimated_prompt_tokens']} "
            f"includes_proposed_message={context['includes_proposed_message']}"
        )
        show_context_limits(context)
        allowance = context.get("request_output_allowance")
        label = (
            json.dumps(allowance)
            if allowance is not None
            else "uncapped_by_harness"
            if context.get("status") in {"estimated_fit", "unbounded_context"}
            else "unavailable"
        )
        typer.echo(f"request_output_allowance={label}")
        if context.get("reason"):
            typer.echo(json.dumps(context["reason"]))
    typer.echo(review["scope_note"])


def show_revert(record: dict[str, Any]) -> None:
    record = _terminal_record(record)
    typer.echo(
        f"revert={record['revert_id']} status={record['status']} "
        f"run={record['request']['run_id']} path={record['request']['path']} "
        f"request_id={record['request']['request_id']}"
    )
    if record.get("reason"):
        typer.echo(record["reason"])
    typer.echo(record["scope_note"])


@app.command()
def revert_file(
    run_id: str = typer.Argument(...),
    path: str = typer.Argument(...),
    request_id: str = typer.Option(
        ..., "--request-id", help="Stable key for this exact file action."
    ),
    user_id: str = typer.Option("cli-user", "--user-id"),
    base_url: str = typer.Option("http://localhost:8000", "--base-url"),
    raw: bool = typer.Option(False, "--json"),
) -> None:
    """Explicitly reverse one recorded file change if its after state still matches."""
    try:
        record = AgentClient(base_url).revert_file(user_id, run_id, path, request_id)
    except Exception as exc:
        typer.echo(
            f"Revert request failed ({type(exc).__name__}); outcome may be unknown. "
            f"Inspect revert-status --request-id {request_id} before choosing any further action. "
            "No automatic retry was made.",
            err=True,
        )
        raise typer.Exit(code=1) from exc
    if raw:
        typer.echo(json.dumps(record, indent=2))
    else:
        show_revert(record)
    if record["status"] != "applied":
        raise typer.Exit(code=2 if record["status"] == "pending" else 1)


@app.command()
def revert_status(
    request_id: str = typer.Option(..., "--request-id"),
    user_id: str = typer.Option("cli-user", "--user-id"),
    base_url: str = typer.Option("http://localhost:8000", "--base-url"),
    raw: bool = typer.Option(False, "--json"),
) -> None:
    """Read one keyed file-action journal record; never performs or retries a file operation."""
    try:
        record = AgentClient(base_url).revert_status(user_id, request_id)
    except Exception as exc:
        typer.echo(f"Revert lookup failed ({type(exc).__name__}).", err=True)
        raise typer.Exit(code=1) from exc
    if raw:
        typer.echo(json.dumps(record, indent=2))
    elif record is None:
        typer.echo("No saved revert request found; no file action was submitted by this lookup.")
    else:
        show_revert(record)
