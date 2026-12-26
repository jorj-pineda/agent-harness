"""Per-turn model token budgets checked before each provider request.

Prompt size is estimated, not tokenized: providers use different tokenizers, and
the harness does not load one per model. The estimate takes the larger of:

- a byte heuristic over the whole prompt (UTF-8 bytes / configured ratio, default 3,
  plus per-message overhead), a heuristic rather than a tokenizer guarantee; and
- the previous request's reported prompt tokens plus the heuristic for messages
  appended since (including the reply), which tracks the provider's own count.
  Reported output tokens are not reused: they can include hidden reasoning that
  may not be sent back. Explicit continuation state is counted by the byte heuristic.

The heuristic alone matters because some backends omit cached prompt tokens
from reported usage. Reported totals remain the authority after each request;
a provider can still exceed a budget the estimate expected to fit.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, Field

from providers.base import ChatMessage, TokenUsage, ToolSpec

from .outcome_types import CompletionStatus

BYTES_PER_TOKEN = 3
MESSAGE_OVERHEAD_TOKENS = 4


def _validate_estimate_ratio(bytes_per_token: float) -> None:
    if isinstance(bytes_per_token, bool) or not 1 <= bytes_per_token <= 8:
        raise ValueError("Estimate bytes per token must be finite and between 1 and 8")


def _tokens_for_bytes(size: int, bytes_per_token: float) -> int:
    return math.ceil(size / bytes_per_token)


def message_size_bytes(message: ChatMessage) -> int:
    """UTF-8 payload bytes counted by the existing heuristic (not wire size)."""
    size = len(message.content.encode("utf-8"))
    if message.continuation is not None:
        size += len(message.continuation.model_dump_json().encode("utf-8"))
    size += len((message.tool_name or "").encode("utf-8"))
    for call in message.tool_calls:
        size += len(call.name.encode("utf-8"))
        size += len(json.dumps(call.arguments, default=str).encode("utf-8"))
    return size


def estimate_message_tokens(
    messages: Sequence[ChatMessage], *, bytes_per_token: float = BYTES_PER_TOKEN
) -> int:
    _validate_estimate_ratio(bytes_per_token)
    size = sum(message_size_bytes(message) for message in messages)
    return _tokens_for_bytes(size, bytes_per_token) + MESSAGE_OVERHEAD_TOKENS * len(messages)


def estimate_tool_tokens(
    tools: Sequence[ToolSpec], *, bytes_per_token: float = BYTES_PER_TOKEN
) -> int:
    _validate_estimate_ratio(bytes_per_token)
    if not tools:
        return 0
    return _tokens_for_bytes(
        len(json.dumps([tool.model_dump() for tool in tools]).encode()), bytes_per_token
    )


class RequestBudgetBlock(BaseModel):
    """Numeric evidence captured at a next-request gate, not a new allowance or lease."""

    format: Literal["request-budget-block-v1"] = "request-budget-block-v1"
    budget: Literal["total", "context"]
    basis: Literal["estimate", "reported_prompt_lower_bound"]
    limit_tokens: int = Field(gt=0, strict=True)
    available_tokens: int = Field(strict=True)
    prompt_tokens: int = Field(ge=0, strict=True)
    minimum_output_tokens: int = Field(ge=0, strict=True)


@dataclass(frozen=True)
class BudgetStop:
    status: CompletionStatus
    reason: str
    request_block: RequestBudgetBlock | None = None


@dataclass
class TokenBudget:
    """Output, total, and context-window budgets for one turn; 0 disables each."""

    max_output: int = 0
    max_request_output: int = 0
    max_total: int = 0
    max_context: int = 0
    min_request_output: int = 1
    bytes_per_token: float = BYTES_PER_TOKEN
    prompt_used: int | None = 0
    completion_used: int | None = 0
    _last_completion_tokens: int | None = None
    _anchor_count: int = 0
    _anchor_tokens: int | None = None
    _cached_tools: Sequence[ToolSpec] | None = None
    _cached_tools_len: int = -1
    _cached_tool_tokens: int = 0

    def __post_init__(self) -> None:
        _validate_estimate_ratio(self.bytes_per_token)

    def tool_tokens(self, tools: Sequence[ToolSpec]) -> int:
        if tools is self._cached_tools and len(tools) == self._cached_tools_len:
            return self._cached_tool_tokens
        tokens = estimate_tool_tokens(tools, bytes_per_token=self.bytes_per_token)
        self._cached_tools = tools
        self._cached_tools_len = len(tools)
        self._cached_tool_tokens = tokens
        return tokens

    def estimate_prompt(self, messages: Sequence[ChatMessage], tools: Sequence[ToolSpec]) -> int:
        heuristic = estimate_message_tokens(
            messages, bytes_per_token=self.bytes_per_token
        ) + self.tool_tokens(tools)
        if self._anchor_tokens is None:
            return heuristic
        anchored = self._anchor_tokens + estimate_message_tokens(
            messages[self._anchor_count :], bytes_per_token=self.bytes_per_token
        )
        return max(heuristic, anchored)

    def request_allowance(
        self, messages: Sequence[ChatMessage], tools: Sequence[ToolSpec]
    ) -> int | None | BudgetStop:
        """Return `max_tokens` for the next request, None for no cap, or why to stop first."""
        allowances: list[int] = []
        if self.max_request_output > 0:
            allowances.append(self.max_request_output)
        if self.max_output > 0 and self.completion_used is not None:
            if self.completion_used >= self.max_output:
                return BudgetStop("budget_exhausted", "Model output-token budget reached.")
            allowances.append(self.max_output - self.completion_used)
        if self.max_total <= 0 and self.max_context <= 0:
            return min(allowances) if allowances else None
        estimate = self.estimate_prompt(messages, tools)
        if self.max_context > 0:
            room = self.max_context - estimate
            if room < self.min_request_output:
                return BudgetStop(
                    "budget_exhausted",
                    f"Estimated prompt of ~{estimate} tokens leaves fewer than "
                    f"{self.min_request_output} output tokens in the {self.max_context}-token "
                    "context limit.",
                    RequestBudgetBlock(
                        budget="context",
                        basis="estimate",
                        limit_tokens=self.max_context,
                        available_tokens=self.max_context,
                        prompt_tokens=estimate,
                        minimum_output_tokens=self.min_request_output,
                    ),
                )
            allowances.append(room)
        if self.max_total > 0 and self.prompt_used is not None and self.completion_used is not None:
            room = self.max_total - self.prompt_used - self.completion_used - estimate
            if room < self.min_request_output:
                return BudgetStop(
                    "budget_exhausted",
                    f"Estimated next request of ~{estimate} prompt tokens does not fit the "
                    f"remaining total token budget ({self.max_total} per turn).",
                    RequestBudgetBlock(
                        budget="total",
                        basis="estimate",
                        limit_tokens=self.max_total,
                        available_tokens=self.max_total - self.prompt_used - self.completion_used,
                        prompt_tokens=estimate,
                        minimum_output_tokens=self.min_request_output,
                    ),
                )
            allowances.append(room)
        return min(allowances) if allowances else None

    def record(self, usage: TokenUsage, prompt_message_count: int) -> None:
        """Add reported usage for a request that sent `prompt_message_count` messages."""
        prompt, completion = usage.prompt_tokens, usage.completion_tokens
        self._last_completion_tokens = completion
        self.prompt_used = (
            self.prompt_used + prompt
            if self.prompt_used is not None and prompt is not None
            else None
        )
        self.completion_used = (
            self.completion_used + completion
            if self.completion_used is not None and completion is not None
            else None
        )
        if prompt is None:
            self._anchor_tokens = None
            return
        self._anchor_count = prompt_message_count
        self._anchor_tokens = prompt

    def mark_unknown(self) -> None:
        self.prompt_used = None
        self.completion_used = None
        self._anchor_tokens = None
        self._last_completion_tokens = None

    def after_response(
        self, *, wants_tools: bool, request_output: int | None = None
    ) -> BudgetStop | None:
        """Decide whether reported usage stops the turn before tools or a final answer."""
        request_cap = self.max_request_output
        if request_output is not None and (request_cap <= 0 or request_output < request_cap):
            request_cap = request_output
        if request_cap > 0:
            if self._last_completion_tokens is None:
                return BudgetStop(
                    "incomplete",
                    "Provider did not report output-token usage; request cap cannot be checked.",
                )
            if self._last_completion_tokens > request_cap:
                return BudgetStop(
                    "budget_exhausted", "Provider exceeded the per-request output-token cap."
                )
        if self.max_output > 0:
            if self.completion_used is None:
                return BudgetStop(
                    "incomplete",
                    "Provider did not report output-token usage; budget cannot be enforced.",
                )
            if self.completion_used > self.max_output:
                return BudgetStop(
                    "budget_exhausted", "Provider exceeded the requested model output-token budget."
                )
            if self.completion_used == self.max_output and wants_tools:
                return BudgetStop("budget_exhausted", "Model output-token budget reached.")
        if self.max_total > 0:
            if self.prompt_used is None or self.completion_used is None:
                return BudgetStop(
                    "incomplete",
                    "Provider did not report token usage; total budget cannot be enforced.",
                )
            used = self.prompt_used + self.completion_used
            if used > self.max_total:
                return BudgetStop(
                    "budget_exhausted", "Reported model tokens exceeded the total token budget."
                )
            if wants_tools and self._next_request_cannot_fit(self.max_total - used):
                assert self._anchor_tokens is not None
                return BudgetStop(
                    "budget_exhausted",
                    "Total token budget cannot fit another model request after these tools.",
                    RequestBudgetBlock(
                        budget="total",
                        basis="reported_prompt_lower_bound",
                        limit_tokens=self.max_total,
                        available_tokens=self.max_total - used,
                        prompt_tokens=self._anchor_tokens,
                        minimum_output_tokens=self.min_request_output,
                    ),
                )
        if self.max_context > 0 and wants_tools and self._next_request_cannot_fit(self.max_context):
            assert self._anchor_tokens is not None
            return BudgetStop(
                "budget_exhausted",
                "Context limit cannot fit another model request after these tools.",
                RequestBudgetBlock(
                    budget="context",
                    basis="reported_prompt_lower_bound",
                    limit_tokens=self.max_context,
                    available_tokens=self.max_context,
                    prompt_tokens=self._anchor_tokens,
                    minimum_output_tokens=self.min_request_output,
                ),
            )
        return None

    def _next_request_cannot_fit(self, room: int) -> bool:
        # The next prompt resends the last one, so its reported size is a lower bound.
        return self._anchor_tokens is not None and (
            self._anchor_tokens + self.min_request_output > room
        )
