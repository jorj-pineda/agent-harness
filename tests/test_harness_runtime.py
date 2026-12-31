from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from harness.config import Settings
from harness.loop import MAX_ITERATIONS_STUB
from harness.prompts import BASE_SYSTEM_PROMPT, coding_prompt, coding_prompt_version
from harness.runtime import build_registry, run_configured_turn
from harness.state import Session, TurnResponse
from memory import FactStore
from providers.base import ToolCall
from tests.api.conftest import ScriptedProvider, make_response
from tools import ToolError


def test_project_check_settings_accept_json_env_and_reject_non_checks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PROJECT_CHECK_ARGV", '["pytest", "-q"]')
    assert Settings(_env_file=None).project_check_argv == ["pytest", "-q"]
    monkeypatch.delenv("PROJECT_CHECK_ARGV")
    alias = ["python3", "-m", "pytest", "-q"]
    assert Settings(_env_file=None, project_check_argv=alias).project_check_argv == alias
    for argv in ([], ["pytest", "--version"], ["bash", "-c", "pytest"]):
        with pytest.raises(ValidationError):
            Settings(_env_file=None, project_check_argv=argv)


async def test_configured_check_is_shown_in_shared_system_prompt(tmp_path: Path) -> None:
    settings = Settings(_env_file=None, project_check_argv=["pytest", "-q", "test_calc.py"])
    provider = ScriptedProvider()
    provider.script(make_response(content="hello"))
    with FactStore(tmp_path / "memory.db") as store:
        await run_configured_turn(
            settings=settings,
            session=Session(workspace_root=str(tmp_path)),
            user_id="dev",
            message="Inspect the code",
            provider=provider,
            fact_store=store,
            registry=build_registry(fact_store=store, user_id="dev", workspace_root=str(tmp_path)),
        )
    assert '["pytest", "-q", "test_calc.py"]' in provider.calls[0][0][0].content


@pytest.mark.parametrize("toolset", ["full", "whole_file"])
async def test_direct_prompt_reaches_shared_provider_without_changing_limits(tmp_path, toolset):
    settings = Settings(_env_file=None, coding_prompt_profile="direct", coding_toolset=toolset)
    provider = ScriptedProvider()
    provider.script(make_response(content="Inspected"))
    with FactStore(tmp_path / "memory.db") as store:
        await run_configured_turn(
            settings=settings,
            session=Session(workspace_root=str(tmp_path)),
            user_id="dev",
            message="Inspect week_key.py",
            provider=provider,
            fact_store=store,
            registry=build_registry(fact_store=store, user_id="dev", workspace_root=str(tmp_path)),
        )
    assert provider.calls[0][0][0].content.startswith(coding_prompt(toolset, "direct"))
    assert coding_prompt_version(toolset, "direct") != coding_prompt_version(toolset, "compact")
    assert "make a formal plan only when needed" in provider.calls[0][0][0].content
    baseline = Settings(_env_file=None, coding_toolset=toolset)
    assert settings.max_tool_iterations == baseline.max_tool_iterations
    assert settings.require_plan_before_edit == baseline.require_plan_before_edit


async def test_runtime_refreshes_memory_without_duplicating_system_message(tmp_path: Path) -> None:
    settings = Settings(_env_file=None)
    session = Session(user_id="dev", workspace_root=str(tmp_path))
    provider = ScriptedProvider()
    provider.script(make_response(content="first"), make_response(content="second"))
    with FactStore(tmp_path / "memory.db") as store:
        registry = build_registry(fact_store=store, user_id="dev", workspace_root=str(tmp_path))
        for message in ("Inspect the code", "Continue"):
            await run_configured_turn(
                settings=settings,
                session=session,
                user_id="dev",
                message=message,
                provider=provider,
                fact_store=store,
                registry=registry,
            )
            store.add("dev", "Use focused changes")
    first, second = [call[0] for call in provider.calls]
    assert first[0].content.startswith(BASE_SYSTEM_PROMPT)
    assert "Use focused changes" not in first[0].content
    assert "Use focused changes" in second[0].content
    assert f"Workspace root: {tmp_path}" in second[0].content
    assert sum(message.role == "system" for message in second) == 1
    assert [message.role for message in second] == ["system", "user", "assistant", "user"]


@pytest.mark.parametrize(
    "policy",
    [
        {"require_plan_before_edit": True},
        {"require_verification_before_finish": True},
        {"max_files_touched_per_turn": 1},
    ],
)
async def test_runtime_applies_configured_policy(tmp_path: Path, policy: dict) -> None:
    settings = Settings(_env_file=None, **policy)
    provider = ScriptedProvider()
    provider.script(
        make_response(
            tool_calls=[
                ToolCall(id="a", name="write_file", arguments={"path": "a.py", "content": "a=1"}),
                ToolCall(id="b", name="write_file", arguments={"path": "b.py", "content": "b=2"}),
            ]
        ),
        make_response(content="Done"),
        make_response(content="Still done"),
    )
    with FactStore(tmp_path / "memory.db") as store:
        response = await run_configured_turn(
            settings=settings,
            session=Session(workspace_root=str(tmp_path)),
            user_id="dev",
            message="Add two modules",
            provider=provider,
            fact_store=store,
            registry=build_registry(fact_store=store, user_id="dev", workspace_root=str(tmp_path)),
        )
    assert response.escalated is True
    assert response.completion_status == "incomplete"
    if policy.get("require_plan_before_edit"):
        assert response.files_touched == []
        assert not (tmp_path / "a.py").exists()
        assert not (tmp_path / "b.py").exists()
    elif policy.get("max_files_touched_per_turn"):
        assert response.files_touched == ["a.py"]
        assert (tmp_path / "a.py").exists()
        assert not (tmp_path / "b.py").exists()
    else:
        assert response.files_touched == ["a.py", "b.py"]
        assert response.verification_status == "not_run"


async def test_runtime_uses_iteration_budget_and_scope_policy(tmp_path: Path) -> None:
    provider = ScriptedProvider()
    provider.script(make_response(tool_calls=[ToolCall(id="a", name="recall_facts", arguments={})]))
    with FactStore(tmp_path / "memory.db") as store:
        registry = build_registry(fact_store=store, user_id="dev", workspace_root=None)
        kwargs = {
            "settings": Settings(_env_file=None, max_tool_iterations=1),
            "session": Session(),
            "user_id": "dev",
            "provider": provider,
            "fact_store": store,
            "registry": registry,
        }
        refused = await run_configured_turn(message="delete .git", **kwargs)
        assert refused.provider == "policy"
        assert refused.completion_status == "blocked"
        assert provider.calls == []
        response = await run_configured_turn(message="Recall my preferences", **kwargs)
    assert response.answer == MAX_ITERATIONS_STUB
    assert len(provider.calls) == 1


async def test_runtime_applies_output_budget_when_provider_omits_usage(tmp_path: Path) -> None:
    provider = ScriptedProvider()
    provider.script(
        make_response(
            tool_calls=[
                ToolCall(
                    id="edit",
                    name="write_file",
                    arguments={"path": "a.py", "content": "a=1"},
                )
            ]
        )
    )
    with FactStore(tmp_path / "memory.db") as store:
        response = await run_configured_turn(
            settings=Settings(_env_file=None, max_completion_tokens_per_turn=5),
            session=Session(workspace_root=str(tmp_path)),
            user_id="dev",
            message="Edit a.py",
            provider=provider,
            fact_store=store,
            registry=build_registry(fact_store=store, user_id="dev", workspace_root=str(tmp_path)),
        )
    assert response.completion_status == "incomplete"
    assert "did not report" in (response.completion_reason or "")
    assert not (tmp_path / "a.py").exists()


async def _run_edit_turn(
    workspace: Path, memory: Path, settings: Settings, *calls: ToolCall
) -> TurnResponse:
    provider = ScriptedProvider()
    provider.script(make_response(tool_calls=list(calls)), make_response(content="Done"))
    with FactStore(memory / "memory.db") as store:
        return await run_configured_turn(
            settings=settings,
            session=Session(workspace_root=str(workspace)),
            user_id="dev",
            message="Fix the module",
            provider=provider,
            fact_store=store,
            registry=build_registry(
                fact_store=store,
                user_id="dev",
                workspace_root=str(workspace),
                command_env={
                    "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
                    "PYTHONDONTWRITEBYTECODE": "1",
                },
            ),
        )


async def test_runtime_reports_turn_changes_and_excludes_preexisting_edits(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "repo"
    workspace.mkdir()
    (workspace / "user_dirty.py").write_text("# user edit before the turn\n", encoding="utf-8")
    (workspace / "remove_me.txt").write_text("x", encoding="utf-8")
    (workspace / "test_side_effect.py").write_text(
        "from pathlib import Path\n"
        "def test_side_effect():\n"
        "    Path('remove_me.txt').unlink()\n"
        "    Path('generated.txt').write_text('from pytest')\n",
        encoding="utf-8",
    )
    response = await _run_edit_turn(
        workspace,
        tmp_path,
        Settings(_env_file=None),
        ToolCall(id="w", name="write_file", arguments={"path": "a.py", "content": "a = 1\n"}),
        ToolCall(id="t", name="run_command", arguments={"argv": ["pytest", "-q"]}),
    )
    changes = response.workspace_changes
    assert changes.status == "tracked"
    assert changes.added == ["a.py", "generated.txt"]
    assert changes.modified == []
    assert changes.deleted == ["remove_me.txt"]
    assert response.files_touched == ["a.py"]
    diffs = {entry.path: entry for entry in changes.diffs}
    assert set(diffs) == {"a.py", "generated.txt", "remove_me.txt"}
    assert "+a = 1\n" in diffs["a.py"].diff
    assert "+from pytest\n\\ No newline at end of file" in diffs["generated.txt"].diff
    assert "-x\n\\ No newline at end of file" in diffs["remove_me.txt"].diff
    assert (workspace / "user_dirty.py").read_text(encoding="utf-8").startswith("# user edit")


async def test_runtime_reports_unavailable_changes_over_limit(tmp_path: Path) -> None:
    workspace = tmp_path / "repo"
    workspace.mkdir()
    (workspace / "one.py").write_text("", encoding="utf-8")
    (workspace / "two.py").write_text("", encoding="utf-8")
    edit = ToolCall(id="w", name="write_file", arguments={"path": "a.py", "content": "a = 1\n"})
    limited = await _run_edit_turn(
        workspace, tmp_path, Settings(_env_file=None, max_tracked_files=1), edit
    )
    assert limited.workspace_changes.status == "unavailable"
    assert "more than 1 tracked files" in (limited.workspace_changes.reason or "")
    assert limited.workspace_changes.added == []
    assert limited.files_touched == ["a.py"]

    disabled = await _run_edit_turn(
        workspace, tmp_path, Settings(_env_file=None, track_workspace_changes=False), edit
    )
    assert disabled.workspace_changes.status == "not_tracked"
    assert disabled.workspace_changes.diffs == []


async def test_runtime_diff_preserves_git_index_and_uses_dirty_start(tmp_path: Path) -> None:
    import subprocess

    workspace = tmp_path / "repo"
    workspace.mkdir()

    def git(*args: str) -> None:
        subprocess.run(["git", "-C", str(workspace), *args], check=True, capture_output=True)

    git("init")
    (workspace / "a.py").write_text("staged = 1\n")
    git("add", "a.py")
    index_before = (workspace / ".git" / "index").read_bytes()
    (workspace / "a.py").write_text("staged = 1\nuser = 2\n")
    response = await _run_edit_turn(
        workspace,
        tmp_path,
        Settings(_env_file=None, max_tool_iterations=1),
        ToolCall(
            id="w",
            name="write_file",
            arguments={
                "path": "a.py",
                "content": "staged = 1\nuser = 2\nagent = 3\n",
            },
        ),
    )
    assert response.completion_status == "budget_exhausted"
    diff = response.workspace_changes.diffs[0].diff
    assert " user = 2\n" in diff
    assert "+agent = 3\n" in diff
    assert "+user = 2\n" not in diff
    assert (workspace / ".git" / "index").read_bytes() == index_before
    assert (workspace / "a.py").read_text() == "staged = 1\nuser = 2\nagent = 3\n"


async def test_runtime_can_disable_diff_capture_without_disabling_paths(tmp_path: Path) -> None:
    workspace = tmp_path / "repo"
    workspace.mkdir()
    response = await _run_edit_turn(
        workspace,
        tmp_path,
        Settings(_env_file=None, max_workspace_diff_bytes=0),
        ToolCall(id="w", name="write_file", arguments={"path": "a.py", "content": "a = 1\n"}),
    )
    assert response.workspace_changes.added == ["a.py"]
    assert response.workspace_changes.diffs == []


async def test_runtime_applies_context_limit_before_provider_request(tmp_path: Path) -> None:
    provider = ScriptedProvider()
    with FactStore(tmp_path / "memory.db") as store:
        response = await run_configured_turn(
            settings=Settings(_env_file=None, max_context_tokens=500),
            session=Session(),
            user_id="dev",
            message="Explain the module",
            provider=provider,
            fact_store=store,
            registry=build_registry(fact_store=store, user_id="dev", workspace_root=None),
        )
    assert provider.calls == []
    assert response.completion_status == "budget_exhausted"
    assert "context limit" in (response.completion_reason or "")


async def test_runtime_bounds_blank_final_recovery(tmp_path: Path) -> None:
    provider = ScriptedProvider()
    provider.script(make_response(content=""), make_response(content=" \n"))
    with FactStore(tmp_path / "memory.db") as store:
        response = await run_configured_turn(
            settings=Settings(_env_file=None, max_tool_iterations=3, max_completion_retries=1),
            session=Session(),
            user_id="dev",
            message="Explain the module",
            provider=provider,
            fact_store=store,
            registry=build_registry(fact_store=store, user_id="dev", workspace_root=None),
        )
    assert len(provider.calls) == 2
    assert response.completion_status == "incomplete"
    assert "empty final answer" in (response.completion_reason or "")
    assert response.answer.strip()


def test_toolset_setting_validates_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CODING_TOOLSET", "whole_file")
    assert Settings(_env_file=None).coding_toolset == "whole_file"
    monkeypatch.setenv("CODING_TOOLSET", "unknown")
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_prompt_profile_setting_validates_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CODING_PROMPT_PROFILE", raising=False)
    assert Settings(_env_file=None).coding_prompt_profile == "legacy"
    monkeypatch.setenv("CODING_PROMPT_PROFILE", "compact")
    assert Settings(_env_file=None).coding_prompt_profile == "compact"
    monkeypatch.setenv("CODING_PROMPT_PROFILE", "direct")
    assert Settings(_env_file=None).coding_prompt_profile == "direct"
    monkeypatch.setenv("CODING_PROMPT_PROFILE", "unknown")
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


async def test_whole_file_toolset_rejects_exact_edits_and_preserves_other_specs(
    tmp_path: Path,
) -> None:
    target = tmp_path / "a.py"
    target.write_text("original\n", encoding="utf-8")
    with FactStore(tmp_path / "memory.db") as store:
        full = build_registry(fact_store=store, user_id="dev", workspace_root=str(tmp_path))
        reduced = build_registry(
            fact_store=store,
            user_id="dev",
            workspace_root=str(tmp_path),
            coding_toolset="whole_file",
        )
        assert reduced.as_tool_specs() == [
            spec for spec in full.as_tool_specs() if spec.name != "replace_text"
        ]
        with pytest.raises(ToolError, match="Unknown tool"):
            await reduced.invoke("replace_text", {"path": "a.py"})
        assert target.read_text(encoding="utf-8") == "original\n"
        await reduced.invoke("write_file", {"path": "a.py", "content": "changed\n"})
        assert target.read_text(encoding="utf-8") == "changed\n"


@pytest.mark.parametrize("mode", ["corrected", "repeated", "tool_limit"])
@pytest.mark.parametrize("shape", ["string", "joined", "separator"])
async def test_string_command_recovery_uses_shared_feedback_and_existing_budgets(
    tmp_path: Path, mode: str, shape: str
) -> None:
    (tmp_path / "test_ok.py").write_text(
        "from pathlib import Path\ndef test_ok():\n    Path('command-ran').write_text('yes')\n",
        encoding="utf-8",
    )
    argv = ["python", "-m", "pytest", "-q", "test_ok.py"]
    malformed: str | list[str] = {
        "string": '["python", "-m", "pytest", "-q", "test_ok.py"]',
        "joined": ["python -m pytest -q test_ok.py"],
        "separator": ["python**,**-m**,**pytest**,**-q**,**test_ok.py**"],
    }[shape]
    provider = ScriptedProvider()
    provider.script(
        make_response(
            tool_calls=[ToolCall(id="bad", name="run_command", arguments={"argv": malformed})]
        ),
        make_response(
            tool_calls=[
                ToolCall(
                    id="retry",
                    name="run_command",
                    arguments={"argv": malformed if mode == "repeated" else argv},
                )
            ]
        ),
        make_response(
            tool_calls=[ToolCall(id="again", name="run_command", arguments={"argv": malformed})]
        )
        if mode == "repeated"
        else make_response(content="Check passed."),
    )
    settings = Settings(
        _env_file=None,
        project_check_argv=argv,
        max_tool_calls_per_turn=1 if mode == "tool_limit" else 24,
    )
    with FactStore(tmp_path / "memory.db") as store:
        response = await run_configured_turn(
            settings=settings,
            session=Session(workspace_root=str(tmp_path)),
            user_id="dev",
            message="Run the configured check",
            provider=provider,
            fact_store=store,
            registry=build_registry(
                fact_store=store,
                user_id="dev",
                workspace_root=str(tmp_path),
                command_env={"PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1"},
            ),
        )
    assert response.tool_calls[0].arguments == {"argv": malformed}
    assert "Resend argv as a JSON array" in (response.tool_calls[0].error or "")
    tool_messages = [m for m in provider.calls[1][0] if m.role == "tool"]
    assert "Resend argv as a JSON array" in tool_messages[-1].content
    assert "https://errors.pydantic.dev" not in tool_messages[-1].content
    assert "input_value=" not in tool_messages[-1].content
    assert (tmp_path / "command-ran").exists() == (mode == "corrected")
    if mode == "corrected":
        assert response.completion_status == "completed"
        assert response.verification_status == "passed"
        assert response.tool_calls[1].arguments == {"argv": argv}
    else:
        assert response.completion_status == (
            "blocked" if mode == "repeated" else "budget_exhausted"
        )
        assert all(call.result is None for call in response.tool_calls)


async def test_runtime_reports_command_changes_to_ignored_metadata(tmp_path: Path) -> None:
    workspace = tmp_path / "repo"
    workspace.mkdir()
    (workspace / ".git").mkdir()
    (workspace / ".git" / "index").write_text("preserved user index")
    (workspace / ".venv").mkdir()
    (workspace / "test_metadata.py").write_text(
        "from pathlib import Path\n"
        "def test_metadata():\n"
        "    Path('.git/new-entry').write_text('command side effect')\n"
        "    Path('.venv').rmdir()\n"
    )
    response = await _run_edit_turn(
        workspace,
        tmp_path,
        Settings(_env_file=None),
        ToolCall(id="check", name="run_command", arguments={"argv": ["pytest", "-q"]}),
    )
    ignored = response.workspace_changes.ignored_entries
    assert ignored.status == "changed"
    assert ignored.modified == [".git"]
    assert ignored.deleted == [".venv"]
    assert ignored.added == [".pytest_cache"]
    assert response.workspace_changes.added == []
    assert response.workspace_changes.modified == []
    assert response.workspace_changes.diffs == []
    assert (workspace / ".git" / "index").read_text() == "preserved user index"


async def test_enabled_checkpoints_require_capture_before_execution(tmp_path: Path) -> None:
    session = Session(user_id="dev", workspace_root=str(tmp_path), checkpoint_turns=True)
    provider = ScriptedProvider()
    provider.script(make_response(content="Must not execute"))
    with FactStore(tmp_path / "facts.db") as store:
        response = await run_configured_turn(
            settings=Settings(_env_file=None),
            session=session,
            user_id="dev",
            message="Inspect code",
            provider=provider,
            fact_store=store,
            registry=build_registry(fact_store=store, user_id="dev", workspace_root=str(tmp_path)),
        )
    assert response.completion_status == "blocked"
    assert provider.calls == []
    assert session.messages == [] and session.turns == []


async def test_shared_runtime_bounds_injected_memory_without_changing_store(tmp_path: Path) -> None:
    from memory.store import FACTS_HEADING, MAX_MEMORY_PROMPT_BYTES, MEMORY_OMISSION_NOTICE

    provider = ScriptedProvider()
    provider.script(make_response(content="Review complete"))
    with FactStore(tmp_path / "memory.db") as store:
        for i in range(20):
            store.add("dev", f"{i}:" + "é" * 2000)
        await run_configured_turn(
            settings=Settings(_env_file=None),
            session=Session(user_id="dev"),
            user_id="dev",
            message="Explain",
            provider=provider,
            fact_store=store,
            registry=build_registry(fact_store=store, user_id="dev", workspace_root=None),
        )
        expected = store.format_for_system_prompt("dev")
        injected = provider.calls[0][0][0].content.split(FACTS_HEADING, 1)[1]
        assert FACTS_HEADING + injected == expected
        assert len(expected.encode()) <= MAX_MEMORY_PROMPT_BYTES
        assert MEMORY_OMISSION_NOTICE in injected
        assert len(store.list("dev")) == 20


async def test_runtime_recall_overflow_feedback_allows_smaller_retry(tmp_path: Path) -> None:
    import json

    from tools.memory import MAX_RECALL_BYTES

    provider = ScriptedProvider()
    provider.script(
        make_response(tool_calls=[ToolCall(id="large", name="recall_facts", arguments={})]),
        make_response(
            tool_calls=[ToolCall(id="small", name="recall_facts", arguments={"max_results": 1})]
        ),
        make_response(content="Reviewed latest note"),
    )
    with FactStore(tmp_path / "memory.db") as store:
        for i in range(8):
            store.add("dev", chr(97 + i) * 4096)
        response = await run_configured_turn(
            settings=Settings(_env_file=None),
            session=Session(user_id="dev"),
            user_id="dev",
            message="Recall engineering notes",
            provider=provider,
            fact_store=store,
            registry=build_registry(fact_store=store, user_id="dev", workspace_root=None),
        )
        assert len(store.list("dev")) == 8
    assert response.completion_status == "completed"
    assert "Reduce max_results" in response.tool_calls[0].error
    assert response.tool_calls[1].error is None
    assert response.tool_calls[1].result == ["h" * 4096]
    error_message = next(m for m in provider.calls[1][0] if m.role == "tool")
    assert "Reduce max_results" in json.loads(error_message.content)
    assert "h" * 4096 not in error_message.content
    result_message = [m for m in provider.calls[2][0] if m.role == "tool"][-1]
    assert json.loads(result_message.content) == ["h" * 4096]
    assert len(result_message.content.encode()) <= MAX_RECALL_BYTES


@pytest.mark.parametrize("toolset", ["full", "whole_file"])
async def test_configured_registry_omits_unavailable_semantic_tool(
    tmp_path: Path, toolset: str
) -> None:
    from tools import Tool

    seen: list[str] = []

    def transform(tool: Tool) -> Tool:
        seen.append(tool.name)
        return tool

    with FactStore(tmp_path / "memory.db") as store:
        registry = build_registry(
            fact_store=store,
            user_id="dev",
            workspace_root=str(tmp_path),
            coding_toolset=toolset,
            code_tool_transform=transform,
        )
        assert "semantic_search" not in registry.names()
        assert "semantic_search" not in seen
        assert {"grep_repo", "read_file", "write_file", "run_command"} <= set(seen)
        assert {"remember_fact", "recall_facts"} <= set(registry.names())
        assert {"remember", "recall"}.isdisjoint(registry.names())
        with pytest.raises(ToolError, match="Unknown tool"):
            await registry.invoke("semantic_search", {"query": "anything"})


async def test_memory_source_tracks_active_turn_without_relabeling_duplicates(
    tmp_path: Path,
) -> None:
    session = Session(user_id="dev")
    provider = ScriptedProvider()
    provider.script(
        make_response(
            tool_calls=[
                ToolCall(
                    id="first",
                    name="remember_fact",
                    arguments={"fact": "durable note", "source_turn_id": "model-supplied"},
                )
            ]
        ),
        make_response(content="Stored"),
        make_response(
            tool_calls=[
                ToolCall(id="second", name="remember_fact", arguments={"fact": "durable note"})
            ]
        ),
        make_response(content="Already known"),
    )
    with FactStore(tmp_path / "memory.db") as store:
        registry = build_registry(
            fact_store=store, user_id="dev", workspace_root=None, memory_session=session
        )
        for message in ["Remember", "Remember again"]:
            await run_configured_turn(
                settings=Settings(_env_file=None),
                session=session,
                user_id="dev",
                message=message,
                provider=provider,
                fact_store=store,
                registry=registry,
            )
        note = store.list("dev")[0]
        assert note.source_turn_id == session.turns[0].turn_id
        assert note.source_turn_id != session.turns[1].turn_id
        assert note.updated_at is None
        # No active turn: a direct factory invocation must not borrow a finished source.
        await registry.invoke("remember_fact", {"fact": "outside configured turn"})
        assert store.list("dev")[0].source_turn_id is None


def test_memory_source_session_owner_mismatch_prevents_registry_binding(tmp_path: Path) -> None:
    with FactStore(tmp_path / "memory.db") as store:
        with pytest.raises(ValueError, match="source session owner"):
            build_registry(
                fact_store=store,
                user_id="dev",
                workspace_root=None,
                memory_session=Session(user_id="other"),
            )
        assert store.list("dev") == store.list("other") == []


async def test_canonical_memory_namespace_preserves_scope_and_records_schema_drift(tmp_path):
    import json

    from harness.configuration_review import compare_profiles
    from harness.execution_profile import capture_execution_profile
    from tools import ToolRegistry
    from tools.memory import register_memory_tools

    root = str(tmp_path / "repo")
    with FactStore(tmp_path / "memory.db") as store:
        canonical = build_registry(fact_store=store, user_id="dev", workspace_root=None)
        legacy = ToolRegistry()
        register_memory_tools(legacy, store=store, user_id="dev")
        old_profile = capture_execution_profile(Settings(_env_file=None), "ollama", legacy)
        current = capture_execution_profile(Settings(_env_file=None), "ollama", canonical)
        drift = compare_profiles(old_profile, current)
        assert drift.status == "changed"
        assert {"tool_names", "tool_specs_sha256"} <= set(drift.changed_fields)
        assert len(
            json.dumps([spec.model_dump(mode="json") for spec in canonical.as_tool_specs()])
        ) < len(json.dumps([spec.model_dump(mode="json") for spec in legacy.as_tool_specs()]))
        for name, args in (("remember", {"note": "must not write"}), ("recall", {})):
            with pytest.raises(ToolError, match="Unknown tool"):
                await canonical.invoke(name, args)
        assert store.list("dev") == []
        store.add("dev", "another workspace", workspace_root=root)
        await canonical.invoke("remember_fact", {"fact": "user preference", "scope": "global"})
        assert await canonical.invoke("recall_facts", {}) == ["user preference"]
        assert [note.fact for note in store.list("dev", scoped=True, workspace_root=root)] == [
            "user preference",
            "another workspace",
        ]


@pytest.mark.parametrize("require_plan", [False, True])
async def test_direct_prompt_edit_respects_optional_plan_policy(tmp_path: Path, require_plan: bool):
    target = tmp_path / "value.py"
    target.write_text("value = 1\n")
    settings = Settings(
        _env_file=None,
        coding_prompt_profile="direct",
        require_plan_before_edit=require_plan,
        max_completion_retries=0,
    )
    provider = ScriptedProvider()
    provider.script(
        make_response(
            tool_calls=[ToolCall(id="read", name="read_file", arguments={"path": "value.py"})]
        ),
        make_response(
            tool_calls=[
                ToolCall(
                    id="edit",
                    name="write_file",
                    arguments={"path": "value.py", "content": "value = 2\n"},
                )
            ]
        ),
        make_response(content="Changed value.py"),
    )
    with FactStore(tmp_path / "facts.db") as store:
        registry = build_registry(fact_store=store, user_id="dev", workspace_root=str(tmp_path))
        spec = next(spec for spec in registry.as_tool_specs() if spec.name == "emit_plan")
        assert "Otherwise a plan is optional" in spec.description
        response = await run_configured_turn(
            settings=settings,
            session=Session(workspace_root=str(tmp_path)),
            user_id="dev",
            message="Change value to 2",
            provider=provider,
            fact_store=store,
            registry=registry,
        )
    assert target.read_text() == ("value = 1\n" if require_plan else "value = 2\n")
    if require_plan:
        assert response.files_touched == []
    else:
        assert response.files_touched == ["value.py"]


async def test_no_plan_toolset_omits_only_plan_and_refuses_dispatch(tmp_path):
    with FactStore(tmp_path / "facts.db") as store:
        full = build_registry(fact_store=store, user_id="dev", workspace_root=str(tmp_path))
        reduced = build_registry(
            fact_store=store, user_id="dev", workspace_root=str(tmp_path), coding_toolset="no_plan"
        )
        assert reduced.as_tool_specs() == [
            spec for spec in full.as_tool_specs() if spec.name != "emit_plan"
        ]
        with pytest.raises(ToolError, match="Unknown tool"):
            await reduced.invoke("emit_plan", {"steps": ["Edit"]})
        provider = ScriptedProvider()
        provider.script(
            make_response(
                tool_calls=[
                    ToolCall(
                        id="edit",
                        name="write_file",
                        arguments={"path": "value.py", "content": "value = 2\n"},
                    )
                ]
            ),
            make_response(content="Changed value.py"),
        )
        settings = Settings(
            _env_file=None, coding_toolset="no_plan", coding_prompt_profile="direct"
        )
        session = Session(workspace_root=str(tmp_path))
        response = await run_configured_turn(
            settings=settings,
            session=session,
            user_id="dev",
            message="Create value.py",
            provider=provider,
            fact_store=store,
            registry=reduced,
        )
        assert response.files_touched == ["value.py"]
        assert all(spec.name != "emit_plan" for spec in provider.calls[0][1])
        from harness.execution_profile import capture_execution_profile

        captured = capture_execution_profile(settings, "ollama", reduced)
        assert captured.settings.coding_toolset == "no_plan"
        assert "emit_plan" not in captured.tool_names


def test_no_plan_refuses_required_planning_before_execution(monkeypatch):
    from pydantic import ValidationError

    with pytest.raises(ValidationError, match="cannot require_plan_before_edit"):
        Settings(_env_file=None, coding_toolset="no_plan", require_plan_before_edit=True)
    monkeypatch.setenv("CODING_TOOLSET", "no_plan")
    monkeypatch.setenv("REQUIRE_PLAN_BEFORE_EDIT", "false")
    assert Settings(_env_file=None).coding_toolset == "no_plan"


@pytest.mark.parametrize("enabled", [False, True])
async def test_runtime_shares_opt_in_report_after_verified_edit(
    tmp_path: Path, enabled: bool
) -> None:
    workspace = tmp_path / "repo"
    workspace.mkdir()
    (workspace / "test_a.py").write_text("import a\n\ndef test_a():\n    assert a.x == 1\n")
    settings = Settings(
        _env_file=None,
        max_tool_iterations=1,
        project_check_argv=["pytest", "-q"],
        report_after_verified_edit=enabled,
    )
    provider = ScriptedProvider()
    provider.script(
        make_response(
            tool_calls=[
                ToolCall(
                    id="a", name="write_file", arguments={"path": "a.py", "content": "x = 1\n"}
                ),
                ToolCall(id="b", name="run_command", arguments={"argv": ["pytest", "-q"]}),
            ]
        ),
        make_response(content="Wrote a.py; pytest -q passed."),
    )
    profiles: list = []
    with FactStore(tmp_path / "memory.db") as store:
        response = await run_configured_turn(
            settings=settings,
            session=Session(workspace_root=str(workspace)),
            user_id="dev",
            message="Define x",
            provider=provider,
            fact_store=store,
            registry=build_registry(fact_store=store, user_id="dev", workspace_root=str(workspace)),
            on_execution_profile=profiles.append,
        )
    assert profiles[0].settings.report_after_verified_edit is enabled
    assert response.verification_status == "passed"
    if enabled:
        assert len(provider.calls) == 2
        assert response.completion_status == "completed"
        assert response.answer == "Wrote a.py; pytest -q passed."
    else:
        assert len(provider.calls) == 1
        assert response.answer == MAX_ITERATIONS_STUB
