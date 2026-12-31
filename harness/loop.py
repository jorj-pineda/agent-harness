"""ReAct loop: pump user input through provider + tools until a final answer.

The loop owns three concerns:

1. **Transcript maintenance** — every user/assistant/tool message is appended
   to `session.messages` in the exact order the provider needs to see it on
   the next call.
2. **Tool dispatch** — when the provider emits `tool_calls`, invoke each via
   the registry, wrap the result back into a `role="tool"` message, and
   record a `ToolCallRecord` on the active `Turn`.
3. **Rule-#5 assembly** — return a `TurnResponse` carrying answer, tool-call
   history, provider name, and wall-clock latency. Grounding (step 7) fills
   in `confidence`/`citations`; memory (step 8) fills in `memory_writes`.

`max_iterations` is a safety net against runaway tool chains. Hitting the
cap returns a stub answer rather than raising — the eval harness scores the
misfire and the session remains usable.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

from providers.base import (
    ChatMessage,
    ChatProvider,
    ProviderCallObservation,
    ProviderError,
    ProviderResponse,
    TokenUsage,
    ToolCall,
    ToolSpec,
)
from tools import ToolError, ToolRegistry

from .access import INSPECTION_BLOCK_REASON, INSPECTION_TOOL_NAMES, execution_registry
from .budget_evidence import BudgetObservation, BudgetObservationKind
from .cancellation import TurnCancellation, TurnCancelled
from .context import BudgetStop, RequestBudgetBlock, TokenBudget
from .grounding import Grounder
from .memory import harvest_memory_writes
from .outcome import (
    harvest_checks,
    harvest_files_touched,
    harvest_patch_summary,
    harvest_tool_errors,
    verification_status,
)
from .outcome_types import CompletionStatus
from .policy import edit_precondition_error, repeated_unchanged_call, unresolved_edit_blocks
from .state import Session, ToolCallRecord, Turn, TurnResponse
from .stream import EventCallback, ToolEndEvent, ToolStartEvent
from .trace import (
    BudgetStopTrace,
    MessageTrace,
    PromptFootprint,
    RequestFailureTrace,
    RequestIdentity,
    RequestTrace,
    ResponseTrace,
    TurnTraceRecord,
    prompt_footprint,
    request_identity,
)
from .transcript import tool_batch_issue, transcript_block_reason

RESULT_SNIPPET_LIMIT = 600

log = logging.getLogger(__name__)

DEFAULT_MAX_ITERATIONS = 8
MAX_ITERATIONS_STUB = "(max tool iterations reached without a final answer)"
FINAL_REPORT_REQUEST = (
    "The tool iteration limit has been reached and tools are no longer available. "
    "Reply with text only: summarize the changes made, the latest check result as "
    "observed, and any unresolved problems."
)


def _now_ms() -> float:
    return time.perf_counter() * 1000.0


def _encode_tool_result(value: Any) -> str:
    """Serialize a tool result into the `content` string of a tool message.

    `default=str` catches exotic types (datetimes, pydantic models, etc.) so
    the provider always receives valid JSON instead of a raise.
    """
    try:
        return json.dumps(value, default=str)
    except (TypeError, ValueError):
        return str(value)


async def run_turn(
    *,
    session: Session,
    user_input: str,
    provider: ChatProvider,
    registry: ToolRegistry,
    max_iterations: int = DEFAULT_MAX_ITERATIONS,
    grounder: Grounder | None = None,
    require_verification_before_finish: bool = False,
    require_plan_before_edit: bool = False,
    max_files_touched_per_turn: int = 0,
    max_tool_calls_per_turn: int = 0,
    max_turn_wall_seconds: float = 0,
    wall_started_at: float | None = None,
    max_completion_tokens_per_turn: int = 0,
    max_request_output_tokens: int = 0,
    max_total_tokens_per_turn: int = 0,
    max_context_tokens: int = 0,
    min_request_output_tokens: int = 1,
    prompt_estimate_bytes_per_token: float = 3,
    max_identical_tool_calls: int = 0,
    max_completion_retries: int = 0,
    required_check: list[str] | None = None,
    report_after_verified_edit: bool = False,
    on_event: EventCallback | None = None,
    trace: list[TurnTraceRecord] | None = None,
    on_budget_observation: Callable[[BudgetObservation], None] | None = None,
    cancellation: TurnCancellation | None = None,
) -> TurnResponse:
    """Drive one user turn to completion via ReAct + tool dispatch.

    Mutates `session` in place (appends to `messages` and `turns`) and
    returns the rule-#5 payload. When `grounder` is provided, fills in
    `confidence` / `citations` / `escalated` from the turn's tool-call
    history; otherwise those fields stay at their defaults.

    `wall_started_at` optionally supplies the configured runtime start on the event
    loop's monotonic clock, so setup/snapshot time cannot reset the dispatch budget.
    Without it, the low-level loop retains its own start time.

    `on_event`, when supplied, observes each tool call (start/end) for live
    streaming — it never alters control flow.
    `report_after_verified_edit` adds one tool-free request once tool iterations are
    exhausted, only when an edit succeeded, the latest configured check passed after it,
    and no edit block is unresolved. An unusable reply keeps the iteration-limit stop.
    `trace`, when supplied, collects normalized request/response and message
    evidence outside model context. It excludes provider raw payloads and does
    not change the response contract. Callers own storage and access control.
    """
    integrity_reason = transcript_block_reason(session.messages)
    if integrity_reason is not None:
        return TurnResponse(
            answer=integrity_reason,
            completion_status="blocked",
            completion_reason=integrity_reason,
            provider=provider.name,
            latency_ms=0.0,
        )
    turn = Turn(user_input=user_input)
    session.turns.append(turn)
    session.messages.append(ChatMessage(role="user", content=user_input))

    registry = execution_registry(registry, inspection_only=session.inspection_only)
    tool_specs = registry.as_tool_specs()
    start = _now_ms()
    final_answer = ""
    max_iterations_reached = False
    completion_status: CompletionStatus = "completed"
    completion_reason: str | None = None
    completion_retries = 0
    budget = TokenBudget(
        max_output=max_completion_tokens_per_turn,
        max_request_output=max_request_output_tokens,
        max_total=max_total_tokens_per_turn,
        max_context=max_context_tokens,
        min_request_output=min_request_output_tokens,
        bytes_per_token=prompt_estimate_bytes_per_token,
    )
    deadline = (
        (wall_started_at if wall_started_at is not None else asyncio.get_running_loop().time())
        + max_turn_wall_seconds
        if max_turn_wall_seconds > 0
        else None
    )
    cancel_reason = "Cancellation requested; owned tool work has settled. Review partial work."
    wall_limit_reason = f"Turn wall-time budget of {max_turn_wall_seconds:g}s reached."

    def observe_budget(
        kind: BudgetObservationKind,
        *,
        usage: TokenUsage | None = None,
        max_tokens: int | None = None,
        call_observation: ProviderCallObservation | None = None,
        request_block: RequestBudgetBlock | None = None,
        footprint: PromptFootprint | None = None,
        identity: RequestIdentity | None = None,
    ) -> None:
        if on_budget_observation is None:
            return
        sized = kind in {"request", "pre_request_stop", "post_response_stop"}
        if sized and footprint is None:
            footprint = prompt_footprint(session.messages, tool_specs, budget)
        if kind == "request" and identity is None:
            identity = request_identity(session.messages, tool_specs, max_tokens)
        on_budget_observation(
            BudgetObservation(
                kind=kind,
                request_block=request_block.model_copy(deep=True) if request_block else None,
                iteration=iteration,
                message_count=len(session.messages),
                estimated_prompt_tokens=footprint.estimated_prompt_tokens if footprint else None,
                heuristic_prompt_tokens=footprint.heuristic_prompt_tokens if footprint else None,
                anchor_adjustment_tokens=footprint.anchor_adjustment_tokens if footprint else None,
                max_tokens=max_tokens,
                identity=identity if kind == "request" else None,
                usage=usage.model_copy(deep=True) if usage is not None else None,
                call_observation=call_observation.model_copy(deep=True)
                if call_observation is not None
                else None,
                prompt_tokens_used=budget.prompt_used if kind != "request_failure" else None,
                completion_tokens_used=budget.completion_used
                if kind != "request_failure"
                else None,
            )
        )

    # The extra iteration is the final reporting phase; it never offers or runs tools.
    for iteration in range(max_iterations + 1):
        if cancellation is not None and cancellation.requested:
            final_answer = "(turn cancelled before task completion)"
            completion_status = "cancelled"
            completion_reason = cancel_reason
            break
        reporting = iteration == max_iterations
        if reporting:
            if not (
                report_after_verified_edit
                and required_check is not None
                and harvest_files_touched(turn.tool_calls)
                and verification_status(turn.tool_calls, required_check=required_check) == "passed"
                and not unresolved_edit_blocks(turn.tool_calls)
            ):
                max_iterations_reached = True
                break
            tool_specs = []
            session.messages.append(ChatMessage(role="user", content=FINAL_REPORT_REQUEST))
        allowance = budget.request_allowance(session.messages, tool_specs)
        if reporting and (
            isinstance(allowance, BudgetStop)
            or (deadline is not None and asyncio.get_running_loop().time() >= deadline)
        ):
            session.messages.pop()
            max_iterations_reached = True
            break
        if isinstance(allowance, BudgetStop):
            stop_footprint = (
                prompt_footprint(session.messages, tool_specs, budget)
                if on_budget_observation is not None or trace is not None
                else None
            )
            observe_budget(
                "pre_request_stop",
                request_block=allowance.request_block,
                footprint=stop_footprint,
            )
            if trace is not None:
                assert stop_footprint is not None
                trace.append(
                    BudgetStopTrace(
                        iteration=iteration,
                        message_count=len(session.messages),
                        status=allowance.status,
                        reason=allowance.reason,
                        footprint=stop_footprint,
                        prompt_tokens_used=budget.prompt_used,
                        completion_tokens_used=budget.completion_used,
                        max_context_tokens=budget.max_context,
                        max_total_tokens=budget.max_total,
                        max_completion_tokens=budget.max_output,
                        max_request_output_tokens=budget.max_request_output,
                        min_request_output_tokens=budget.min_request_output,
                    )
                )
            final_answer = "(model token budget exhausted before task completion)"
            completion_status = allowance.status
            completion_reason = allowance.reason
            break
        if deadline is not None and asyncio.get_running_loop().time() >= deadline:
            final_answer = "(turn stopped before task completion)"
            completion_status = "budget_exhausted"
            completion_reason = wall_limit_reason
            break
        sent_count = len(session.messages)
        req_footprint = (
            prompt_footprint(session.messages, tool_specs, budget)
            if on_budget_observation is not None or trace is not None
            else None
        )
        req_identity = (
            request_identity(session.messages, tool_specs, allowance)
            if on_budget_observation is not None or trace is not None
            else None
        )
        observe_budget(
            "request", max_tokens=allowance, footprint=req_footprint, identity=req_identity
        )
        if trace is not None and reporting:
            trace.append(
                MessageTrace(
                    kind="recovery",
                    iteration=iteration,
                    message=session.messages[-1].model_copy(deep=True),
                )
            )
        if trace is not None:
            assert req_footprint is not None
            trace.append(
                RequestTrace(
                    iteration=iteration,
                    message_count=sent_count,
                    estimated_prompt_tokens=req_footprint.estimated_prompt_tokens,
                    max_tokens=allowance,
                    identity=req_identity,
                    footprint=req_footprint,
                    initial_messages=[m.model_copy(deep=True) for m in session.messages]
                    if iteration == 0
                    else [],
                )
            )

        request_output: int | None = allowance

        async def request_model(
            max_tokens: int | None = request_output, specs: list[ToolSpec] = tool_specs
        ) -> ProviderResponse:
            if max_tokens is None:
                return await provider.chat(session.messages, tools=specs)
            return await provider.chat(session.messages, tools=specs, max_tokens=max_tokens)

        budget_timeout = asyncio.timeout_at(deadline)
        try:
            async with budget_timeout:
                response = (
                    await cancellation.run(request_model)
                    if cancellation is not None
                    else await request_model()
                )
        except TurnCancelled:
            observe_budget("request_failure")
            if trace is not None:
                trace.append(
                    RequestFailureTrace(iteration=iteration, exception_type="TurnCancelled")
                )
            budget.mark_unknown()
            final_answer = "(turn cancelled before task completion)"
            completion_status = "cancelled"
            completion_reason = cancel_reason
            break
        except TimeoutError:
            observe_budget("request_failure")
            if not budget_timeout.expired():
                if trace is not None:
                    trace.append(
                        RequestFailureTrace(iteration=iteration, exception_type="TimeoutError")
                    )
                raise
            if trace is not None:
                trace.append(
                    RequestFailureTrace(iteration=iteration, exception_type="TimeoutError")
                )
            budget.mark_unknown()
            final_answer = "(turn stopped before task completion)"
            completion_status = "budget_exhausted"
            completion_reason = wall_limit_reason
            break
        except (Exception, asyncio.CancelledError) as exc:
            call_observation = (
                exc.failure.call_observation if isinstance(exc, ProviderError) else None
            )
            observe_budget("request_failure", call_observation=call_observation)
            if trace is not None:
                trace.append(
                    RequestFailureTrace(
                        iteration=iteration,
                        exception_type=type(exc).__name__,
                        call_observation=call_observation,
                    )
                )
            raise
        if trace is not None:
            trace.append(
                ResponseTrace(
                    iteration=iteration,
                    content=response.content,
                    tool_calls=[call.model_copy(deep=True) for call in response.tool_calls],
                    finish_reason=response.finish_reason,
                    usage=response.usage.model_copy(deep=True),
                    model=response.model,
                    latency_ms=response.latency_ms,
                    call_observation=response.call_observation,
                    continuation=response.continuation,
                )
            )
        budget.record(response.usage, sent_count)
        observe_budget("response", usage=response.usage, call_observation=response.call_observation)
        if deadline is not None and asyncio.get_running_loop().time() >= deadline:
            final_answer = "(turn stopped before task completion)"
            completion_status = "budget_exhausted"
            completion_reason = wall_limit_reason
            break

        if cancellation is not None and cancellation.requested:
            final_answer = "(turn cancelled before task completion)"
            completion_status = "cancelled"
            completion_reason = cancel_reason
            break

        incomplete_reasons = {
            "length": "The model response was truncated.",
            "content_filter": "The provider filtered the response.",
            "error": "The provider reported an error finish reason.",
        }
        if reporting and (
            response.finish_reason != "stop" or response.tool_calls or not response.content.strip()
        ):
            session.messages.pop()
            max_iterations_reached = True
            break
        usable_calls = [] if response.finish_reason in incomplete_reasons else response.tool_calls
        batch_issue = tool_batch_issue(usable_calls)
        if batch_issue is not None:
            final_answer = "(model returned an invalid tool-call batch; no tools dispatched)"
            completion_status = "incomplete"
            completion_reason = f"Tool-call integrity check failed ({batch_issue})."
            break
        if session.inspection_only and any(
            call.name not in INSPECTION_TOOL_NAMES for call in usable_calls
        ):
            final_answer = INSPECTION_BLOCK_REASON
            completion_status = "blocked"
            completion_reason = INSPECTION_BLOCK_REASON
            session.messages.append(ChatMessage(role="assistant", content=final_answer))
            break
        session.messages.append(
            ChatMessage(
                role="assistant",
                content=response.content,
                tool_calls=list(usable_calls),
                continuation=response.continuation,
            )
        )

        if response.finish_reason in incomplete_reasons:
            final_answer = response.content
            completion_status = "incomplete"
            completion_reason = incomplete_reasons[response.finish_reason]
            break

        budget_stop = budget.after_response(
            wants_tools=bool(usable_calls), request_output=request_output
        )
        if budget_stop is not None:
            post_footprint = (
                prompt_footprint(session.messages, tool_specs, budget)
                if on_budget_observation is not None or trace is not None
                else None
            )
            observe_budget(
                "post_response_stop",
                request_block=budget_stop.request_block,
                footprint=post_footprint,
            )
            if trace is not None:
                assert post_footprint is not None
                trace.append(
                    BudgetStopTrace(
                        stage="post_response",
                        requested_tool_count=len(usable_calls),
                        iteration=iteration,
                        message_count=len(session.messages),
                        status=budget_stop.status,
                        reason=budget_stop.reason,
                        footprint=post_footprint,
                        prompt_tokens_used=budget.prompt_used,
                        completion_tokens_used=budget.completion_used,
                        max_context_tokens=budget.max_context,
                        max_total_tokens=budget.max_total,
                        max_completion_tokens=budget.max_output,
                        max_request_output_tokens=budget.max_request_output,
                        min_request_output_tokens=budget.min_request_output,
                    )
                )
        if budget_stop is not None and not usable_calls:
            final_answer = response.content
            completion_status = budget_stop.status
            completion_reason = budget_stop.reason
            break

        if not usable_calls:
            missing_answer = not response.content.strip()
            checked = verification_status(turn.tool_calls, required_check=required_check)
            edited = bool(harvest_files_touched(turn.tool_calls))
            blocked = unresolved_edit_blocks(turn.tool_calls)
            needs_check = require_verification_before_finish and edited and checked != "passed"
            if missing_answer or needs_check or blocked:
                if completion_retries < max_completion_retries and iteration + 1 < max_iterations:
                    guidance = ""
                    if blocked:
                        guidance = (
                            f"The edits to {', '.join(blocked)} were blocked. Resolve the tool "
                            "error or report the task as incomplete."
                        )
                    elif needs_check:
                        guidance = (
                            f"The latest edit is not verified. Run the configured check "
                            f"{json.dumps(required_check)} after editing, repair any failure, "
                            "then report the observed result."
                            if required_check is not None
                            else "The latest edit is not verified. Run a relevant check after "
                            "editing, repair any failure, then report the observed result."
                        )
                    if missing_answer:
                        guidance = (
                            "Your final reply was empty. Continue the task if needed, then "
                            "provide a non-empty answer with the observed result and any "
                            "unresolved problems."
                        ) + (f" {guidance}" if guidance else "")
                    recovery_message = ChatMessage(role="user", content=guidance)
                    session.messages.append(recovery_message)
                    if trace is not None:
                        trace.append(
                            MessageTrace(
                                kind="recovery",
                                iteration=iteration,
                                message=recovery_message.model_copy(deep=True),
                            )
                        )
                    completion_retries += 1
                    continue
                completion_status = "incomplete"
                reason = ""
                if blocked:
                    reason = f"Edits blocked for: {', '.join(blocked)}."
                elif needs_check:
                    reason = f"Final edits are not verified ({checked})."
                completion_reason = (
                    "The model returned an empty final answer." + (f" {reason}" if reason else "")
                    if missing_answer
                    else reason
                )
            final_answer = (
                "(model returned an empty final answer before task completion)"
                if missing_answer
                else response.content
            )
            break

        stop_reason = budget_stop.reason if budget_stop is not None else None
        stop_status: CompletionStatus = (
            budget_stop.status if budget_stop is not None else "completed"
        )
        batch_start = len(turn.tool_calls)
        for tc in usable_calls:
            if on_event is not None:
                await on_event(ToolStartEvent(tool=tc.name, arguments=dict(tc.arguments)))
            tool_start = _now_ms()
            result: Any = None
            error: str | None = None
            interrupted = False
            try:
                if cancellation is not None and cancellation.requested:
                    stop_reason = cancel_reason
                    stop_status = "cancelled"
                if stop_reason is not None:
                    raise ToolError("Tool not executed: this turn has already stopped.")
                if deadline is not None and asyncio.get_running_loop().time() >= deadline:
                    stop_reason = wall_limit_reason
                    stop_status = "budget_exhausted"
                    raise ToolError(f"Tool not executed: {stop_reason}")
                if max_tool_calls_per_turn > 0 and len(turn.tool_calls) >= max_tool_calls_per_turn:
                    stop_reason = f"Tool-call limit of {max_tool_calls_per_turn} reached."
                    stop_status = "budget_exhausted"
                    raise ToolError(f"Tool not executed: {stop_reason}")
                if repeated_unchanged_call(
                    tc.name,
                    tc.arguments,
                    turn.tool_calls,
                    max_identical=max_identical_tool_calls,
                ):
                    stop_reason = f"Repeated unchanged call to {tc.name!r}."
                    stop_status = "blocked"
                    raise ToolError(f"Tool not executed: {stop_reason}")
                if tc.arguments_error is not None:
                    raise ToolError(tc.arguments_error)
                precondition_error = edit_precondition_error(
                    tc.name,
                    tc.arguments,
                    turn.tool_calls,
                    require_plan=require_plan_before_edit,
                    max_files=max_files_touched_per_turn,
                )
                if precondition_error is not None:
                    raise ToolError(precondition_error)

                async def invoke_tool(call: ToolCall = tc) -> Any:
                    return await registry.invoke(call.name, call.arguments)

                result = (
                    await cancellation.run(invoke_tool)
                    if cancellation is not None
                    else await invoke_tool()
                )
            except TurnCancelled:
                interrupted = True
                stop_reason = cancel_reason
                stop_status = "cancelled"
                error = "Tool interrupted by cancellation; work has settled, result unavailable."
            except ToolError as exc:
                error = str(exc)
            tool_latency = _now_ms() - tool_start

            turn.tool_calls.append(
                ToolCallRecord(
                    name=tc.name,
                    arguments=dict(tc.arguments),
                    result=result,
                    error=error,
                    latency_ms=tool_latency,
                    interrupted=interrupted,
                )
            )
            payload = error if error is not None else result
            encoded_payload = _encode_tool_result(payload)
            if on_event is not None:
                await on_event(
                    ToolEndEvent(
                        tool=tc.name,
                        latency_ms=tool_latency,
                        error=error,
                        result_snippet=encoded_payload[:RESULT_SNIPPET_LIMIT],
                    )
                )
            tool_message = ChatMessage(
                role="tool",
                content=encoded_payload,
                tool_call_id=tc.id,
                tool_name=tc.name,
            )
            session.messages.append(tool_message)
            if trace is not None:
                trace.append(
                    MessageTrace(
                        kind="tool_result",
                        iteration=iteration,
                        message=tool_message.model_copy(deep=True),
                    )
                )
        # A single response can already exhaust the identical-failure allowance.
        # Keep its tool results, but do not pay for another model call to discover
        # a repetition that has already happened. Successful calls retain the
        # existing pre-dispatch repeat policy, as do failures across responses.
        if (
            stop_reason is None
            and max_identical_tool_calls > 1
            and len(turn.tool_calls) - batch_start >= max_identical_tool_calls
            and turn.tool_calls[-1].error is not None
            and repeated_unchanged_call(
                turn.tool_calls[-1].name,
                turn.tool_calls[-1].arguments,
                turn.tool_calls,
                max_identical=max_identical_tool_calls,
            )
        ):
            stop_reason = f"Repeated unchanged failed call to {turn.tool_calls[-1].name!r}."
            stop_status = "blocked"
        if cancellation is not None and cancellation.requested:
            stop_reason = cancel_reason
            stop_status = "cancelled"
        if stop_reason is not None:
            final_answer = "(tool execution stopped before task completion)"
            completion_status = stop_status
            completion_reason = stop_reason
            break
    if max_iterations_reached:
        final_answer = MAX_ITERATIONS_STUB
        completion_status = "budget_exhausted"
        completion_reason = "Model iteration limit reached before completion."
        log.warning(
            "harness=run_turn max_iterations=%d reached without final answer",
            max_iterations,
        )

    turn.final_answer = final_answer
    turn.finished_at = datetime.now(UTC)
    turn.memory_writes = harvest_memory_writes(turn.tool_calls)

    grounding = (
        grounder.ground(
            answer=final_answer,
            tool_calls=turn.tool_calls,
            max_iterations_reached=max_iterations_reached,
        )
        if grounder is not None
        else None
    )

    files_touched = harvest_files_touched(turn.tool_calls)
    patch_summary = harvest_patch_summary(turn.tool_calls)
    checked = verification_status(turn.tool_calls, required_check=required_check)
    verification_ran = checked == "passed"
    escalated = (grounding.escalated if grounding else False) or completion_status != "completed"

    return TurnResponse(
        answer=final_answer,
        confidence=grounding.confidence if grounding else None,
        citations=list(grounding.citations) if grounding else [],
        escalated=escalated,
        tool_calls=list(turn.tool_calls),
        memory_writes=list(turn.memory_writes),
        files_touched=files_touched,
        verification_ran=verification_ran,
        verification_status=checked,
        check_attempts=harvest_checks(turn.tool_calls, required_check=required_check),
        tool_errors=harvest_tool_errors(turn.tool_calls),
        token_usage=TokenUsage(
            prompt_tokens=budget.prompt_used, completion_tokens=budget.completion_used
        ),
        completion_status=completion_status,
        completion_reason=completion_reason,
        patch_summary=patch_summary,
        provider=provider.name,
        latency_ms=_now_ms() - start,
    )
