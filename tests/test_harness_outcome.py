from __future__ import annotations

import pytest

from harness.outcome import (
    harvest_checks,
    harvest_files_touched,
    harvest_patch_summary,
    harvest_tool_errors,
    harvest_verification_ran,
    is_verification_command,
    verification_status,
)
from harness.state import ToolCallRecord


def test_check_attempts_distinguish_failure_unavailable_and_stale_evidence() -> None:
    calls = [
        ToolCallRecord(
            name="run_command",
            arguments={"argv": ["pytest", "-q"]},
            result={"exit_code": 1, "success": False},
        ),
        ToolCallRecord(name="write_file", arguments={"path": "a.py"}, result={"path": "a.py"}),
        ToolCallRecord(
            name="run_command", arguments={"argv": ["ruff", "check", "."]}, error="missing"
        ),
        ToolCallRecord(
            name="run_command",
            arguments={"argv": ["pytest", "-q"]},
            result={"exit_code": 0, "success": True},
        ),
    ]
    checks = harvest_checks(calls, required_check=["pytest", "-q"])
    assert [(c.status, c.relevant, c.superseded_by_edit, c.exit_code) for c in checks] == [
        ("failed", True, True, 1),
        ("unavailable", False, False, None),
        ("passed", True, False, 0),
    ]
    assert harvest_tool_errors(calls) == ["run_command: missing"]


def test_is_verification_command_accepts_pytest_ruff_mypy() -> None:
    assert is_verification_command(["pytest", "tests/"])
    assert is_verification_command(["ruff", "check", "."])
    assert is_verification_command(["mypy", "."])
    assert is_verification_command(["python", "-m", "pytest", "test_calc.py"])
    assert is_verification_command(["python3", "-m", "pytest", "test_calc.py"])


def test_is_verification_command_rejects_git_and_shell() -> None:
    assert not is_verification_command(["git", "diff"])
    assert not is_verification_command(["bash", "-c", "pytest"])
    assert not is_verification_command(["pytest", "--version"])
    assert not is_verification_command(["ruff", "--help"])
    assert not is_verification_command(["ruff"])
    assert not is_verification_command(["python", "-m", "pytest", "--collect-only"])
    for args in (["--version"], ["--help"], ["--collect-only"]):
        assert not is_verification_command(["python3", "-m", "pytest", *args])
    assert not is_verification_command(["python3", "-m", "unittest"])
    assert not is_verification_command(["python3", "-c", "print(1)"])


@pytest.mark.parametrize(
    "prefix", [["pytest"], ["python", "-m", "pytest"], ["python3", "-m", "pytest"]]
)
def test_collection_alias_cannot_certify_checks(prefix):
    argv = [*prefix, "--co", "-q"]
    assert not is_verification_command(argv)
    call = ToolCallRecord(
        name="run_command",
        arguments={"argv": argv},
        result={"success": True, "exit_code": 0},
        latency_ms=1,
    )
    assert verification_status([call]) == "not_run"
    assert not harvest_verification_ran([call])


async def test_real_collection_success_does_not_mean_failing_test_passed(tmp_path):
    import sys

    from tools.process import run_process

    (tmp_path / "test_failing.py").write_text("def test_fails():\n    assert False\n")
    result = await run_process(
        [sys.executable, "-m", "pytest", "--co", "-q"],
        cwd=tmp_path,
        timeout_seconds=30,
        output_limit=12000,
        env={"PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1"},
    )
    assert result.exit_code == 0
    assert "test_fails" in result.stdout
    call = ToolCallRecord(
        name="run_command",
        arguments={"argv": ["python", "-m", "pytest", "--co", "-q"]},
        result={"exit_code": result.exit_code, "success": True},
    )
    assert verification_status([call]) == "not_run"


@pytest.mark.parametrize(
    "argv",
    [
        ["pytest", "--fixtures"],
        ["pytest", "--funcargs"],
        ["pytest", "--fixtures-per-test"],
        ["pytest", "--markers"],
        ["python3", "-m", "pytest", "--setup-only"],
        ["python", "-m", "pytest", "--setup-plan"],
        ["ruff", "check", "--show-files"],
        ["ruff", "check", "--show-settings"],
    ],
)
def test_inspection_only_invocations_do_not_count_as_verification(argv):
    assert not is_verification_command(argv)
    call = ToolCallRecord(
        name="run_command", arguments={"argv": argv}, result={"exit_code": 0, "success": True}
    )
    assert verification_status([call]) == "not_run"


PASSES_WITHOUT_CHECKING = [
    "ruff check -e .",
    "ruff check . -e",
    "ruff check -qe .",
    "ruff check --add-noqa .",
    "ruff check --add-noqa=reason .",
    "ruff check --fix-only .",
    "ruff check --diff .",
    "ruff check --stdin-filename app.py -",
    "ruff check --stdin-filename=app.py -",
    "ruff check -",
    "pytest -VV",
    "pytest -qVV",
    "pytest -qh",
    "pytest --cache-show",
    "pytest --cache-show=*",
    "python -m pytest --cache-show *",
    "mypy -vV",
    "mypy --vers",
    "mypy --hel",
    "mypy -c pass",
    "mypy -cpass",
    "mypy --command=pass",
    "pytest --collectonly",
    "pytest --setuponly",
    "python -m pytest --setupplan",
    "mypy --dump-graph .",
    "pytest @args.txt",
    "mypy @args.txt",
    "ruff check @args.txt",
    "mypy --shadow-file bad.py empty.py bad.py",
    "mypy --shadow-f bad.py empty.py bad.py",
    "ruff check --ignore ALL .",
    "ruff check --ignore=ALL .",
    "ruff check --ignore E501,ALL .",
    "ruff check --extend-ignore ALL .",
    "ruff check --extend-ignore=E501,ALL .",
    "pytest -o addopts=--co",
    "pytest -oaddopts=--co",
    "pytest -qo addopts=--collect-only",
    "pytest -qoaddopts=--setup-only",
    "pytest --override-ini addopts=--co",
    "pytest --override-ini=addopts=--setupplan",
    "python -m pytest -o addopts=--co",
]


@pytest.mark.parametrize("command", PASSES_WITHOUT_CHECKING)
def test_options_that_pass_without_checking_do_not_count(command):
    from pydantic import ValidationError

    from harness.config import Settings

    argv = command.split()
    call = ToolCallRecord(
        name="run_command", arguments={"argv": argv}, result={"exit_code": 0, "success": True}
    )
    assert verification_status([call]) == "not_run"
    with pytest.raises(ValidationError):
        Settings(_env_file=None, project_check_argv=argv)


@pytest.mark.parametrize(
    "argv",
    [
        ["pytest", "-o", "addopts=--collect-only -q"],
        ["pytest", "--override-ini", "addopts=-q --cache-show"],
        ["pytest", "-o", "addopts=-q -o addopts=--co"],
        ["pytest", "-o", "addopts='unterminated"],
    ],
)
def test_pytest_addopts_override_with_non_checking_flags_does_not_count(argv):
    from pydantic import ValidationError

    from harness.config import Settings

    call = ToolCallRecord(
        name="run_command", arguments={"argv": argv}, result={"exit_code": 0, "success": True}
    )
    assert verification_status([call]) == "not_run"
    with pytest.raises(ValidationError):
        Settings(_env_file=None, project_check_argv=argv)


@pytest.mark.parametrize(
    "command",
    [
        "ruff check --fix .",
        "ruff check -nq --select E .",
        "ruff check -ofile.txt .",
        "ruff check --exit-non-zero-on-fix .",
        "ruff check --ignore E501 .",
        "ruff check --extend-ignore E501,W503 .",
        "pytest -xvs tests/test_a.py",
        "pytest -kVersion",
        "pytest -k hex",
        "pytest -qkhelp",
        "pytest -rA --tb=short",
        "pytest -pno:cacheprovider",
        "pytest -Werror::DeprecationWarning:the",
        "pytest -cother.ini",
        "pytest --cache-clear --setup-show",
        "pytest -o log_cli=true",
        "pytest -o addopts=-q",
        "pytest --override-ini=addopts=",
        "python3 -m pytest -mhardware",
        "mypy --strict -v .",
        "mypy -pharness",
        "mypy -mharness.config",
        "mypy --verbose --config-file mypy.ini",
    ],
)
def test_ordinary_check_options_still_count(command):
    call = ToolCallRecord(
        name="run_command",
        arguments={"argv": command.split()},
        result={"exit_code": 0, "success": True},
    )
    assert verification_status([call]) == "passed"


def test_ruff_forced_success_cannot_certify_or_be_configured_as_verification():
    from pydantic import ValidationError

    from harness.config import Settings

    argv = ["ruff", "check", "--exit-zero", "."]
    assert not is_verification_command(argv)
    with pytest.raises(ValidationError):
        Settings(_env_file=None, project_check_argv=argv)
    call = ToolCallRecord(
        name="run_command",
        arguments={"argv": argv},
        result={"exit_code": 0, "success": True},
    )
    assert verification_status([call]) == "not_run"


async def test_real_ruff_forced_zero_with_diagnostics_is_not_verification(tmp_path):
    import shutil

    from tools.process import run_process

    (tmp_path / "broken.py").write_text("import unused_name\n")
    executable = shutil.which("ruff")
    assert executable is not None
    result = await run_process(
        [executable, "check", "--isolated", "--no-cache", "--exit-zero", "."],
        cwd=tmp_path,
        timeout_seconds=30,
        output_limit=12000,
    )
    assert result.exit_code == 0
    assert "F401" in result.stdout
    assert not is_verification_command(["ruff", "check", "--exit-zero", "."])


def test_harvest_files_touched_collects_successful_writes_in_order() -> None:
    calls = [
        ToolCallRecord(
            name="write_file",
            arguments={"path": "a.py"},
            result={"path": "a.py", "bytes_written": 10},
        ),
        ToolCallRecord(
            name="write_file",
            arguments={"path": "b.py"},
            error="boom",
        ),
        ToolCallRecord(
            name="write_file",
            arguments={"path": "a.py"},
            result={"path": "a.py", "bytes_written": 12},
        ),
        ToolCallRecord(
            name="write_file",
            arguments={"path": "c.py"},
            result={"path": "c.py", "bytes_written": 3},
        ),
    ]

    assert harvest_files_touched(calls) == ["a.py", "c.py"]


def test_harvest_patch_summary_formats_successful_writes() -> None:
    calls = [
        ToolCallRecord(
            name="write_file",
            arguments={"path": "calc.py"},
            result={"path": "calc.py", "bytes_written": 180},
        ),
        ToolCallRecord(
            name="write_file",
            arguments={"path": "other.py"},
            error="denied",
        ),
        ToolCallRecord(
            name="write_file",
            arguments={"path": "note.txt"},
            result={"path": "note.txt", "bytes_written": 12},
        ),
    ]

    assert harvest_patch_summary(calls) == [
        "calc.py (180 bytes written)",
        "note.txt (12 bytes written)",
    ]


@pytest.mark.parametrize("invalid", [True, -1, "12", None])
def test_patch_summary_omits_untrustworthy_byte_counts(invalid):
    call = ToolCallRecord(name="write_file", result={"path": "a.py", "bytes_written": invalid})
    assert harvest_patch_summary([call]) == ["a.py"]
    assert harvest_files_touched([call]) == ["a.py"]


def test_harvest_targeted_replacement_counts_as_file_edit() -> None:
    calls = [
        ToolCallRecord(
            name="replace_text",
            arguments={"path": "calc.py"},
            result={"path": "calc.py", "replacement_count": 1, "bytes_written": 50},
        )
    ]
    assert harvest_files_touched(calls) == ["calc.py"]
    assert harvest_patch_summary(calls) == ["calc.py (replaced 1 text span)"]


def test_harvest_verification_ran_requires_successful_pytest() -> None:
    failing = ToolCallRecord(
        name="run_command",
        arguments={"argv": ["pytest", "test_calc.py"]},
        result={"success": False, "exit_code": 1},
    )
    passing = ToolCallRecord(
        name="run_command",
        arguments={"argv": ["pytest", "test_calc.py"]},
        result={"success": True, "exit_code": 0},
    )

    assert harvest_verification_ran([failing]) is False
    assert harvest_verification_ran([failing, passing]) is True


def test_verification_tracks_latest_edit_and_later_check_failure() -> None:
    passing = ToolCallRecord(
        name="run_command",
        arguments={"argv": ["pytest", "-q"]},
        result={"success": True},
    )
    failing = ToolCallRecord(
        name="run_command",
        arguments={"argv": ["pytest", "-q"]},
        result={"success": False},
    )
    edit = ToolCallRecord(name="write_file", result={"path": "calc.py"})
    assert verification_status([passing, edit]) == "stale"
    assert not harvest_verification_ran([passing, edit])
    assert verification_status([edit, passing, failing]) == "failed"
    assert not harvest_verification_ran([edit, passing, failing])
    assert verification_status([edit, failing, passing]) == "passed"


def test_configured_check_requires_exact_argv() -> None:
    edit = ToolCallRecord(name="write_file", result={"path": "calc.py"})
    other_check = ToolCallRecord(
        name="run_command",
        arguments={"argv": ["ruff", "check", "."]},
        result={"success": True},
    )
    required_check = ToolCallRecord(
        name="run_command",
        arguments={"argv": ["pytest", "-q"]},
        result={"success": True},
    )
    assert verification_status([edit, other_check], required_check=["pytest", "-q"]) == "not_run"
    assert not harvest_verification_ran([edit, other_check], required_check=["pytest", "-q"])
    assert (
        verification_status([edit, other_check, required_check], required_check=["pytest", "-q"])
        == "passed"
    )


def test_python3_checks_preserve_exact_configuration_and_latest_check_status() -> None:
    argv = ["python3", "-m", "pytest", "-q"]
    passing = ToolCallRecord(
        name="run_command",
        arguments={"argv": argv},
        result={"argv": ["python", *argv[1:]], "success": True, "exit_code": 0},
    )
    failing = ToolCallRecord(
        name="run_command",
        arguments={"argv": argv},
        result={"success": False, "exit_code": 1},
    )
    edit = ToolCallRecord(name="write_file", result={"path": "calc.py"})
    assert verification_status([edit, passing], required_check=argv) == "passed"
    assert verification_status([passing, edit], required_check=argv) == "stale"
    assert verification_status([edit, passing, failing], required_check=argv) == "failed"
    canonical = ["python", *argv[1:]]
    assert verification_status([edit, passing], required_check=canonical) == "not_run"
    checks = harvest_checks([passing], required_check=argv)
    assert [(c.argv, c.status, c.relevant) for c in checks] == [(argv, "passed", True)]
    assert not harvest_checks([passing], required_check=canonical)[0].relevant


def test_summary_uses_the_same_unavailable_and_stale_evidence_as_details():
    unavailable = ToolCallRecord(
        name="run_command",
        arguments={"argv": ["pytest", "-q"]},
        error="Tool not executed: token budget exhausted",
    )
    edit = ToolCallRecord(name="write_file", result={"path": "a.py"})
    assert harvest_checks([unavailable])[0].status == "unavailable"
    assert verification_status([unavailable]) == "unavailable"
    assert not harvest_verification_ran([unavailable])
    assert verification_status([unavailable, edit]) == "stale"


def test_invalid_argv_is_not_a_check_in_either_summary_or_details():
    malformed = ToolCallRecord(
        name="run_command", arguments={"argv": ["pytest", 123]}, error="invalid arguments"
    )
    assert harvest_checks([malformed]) == []
    assert verification_status([malformed]) == "not_run"


@pytest.mark.parametrize(
    "result",
    [
        {"success": True, "exit_code": 1},
        {"success": False, "exit_code": 0},
        {"success": True, "exit_code": True},
        {"success": True, "exit_code": "0"},
        {"success": "true", "exit_code": 0},
        {"exit_code": 0},
        {},
    ],
)
def test_inconsistent_check_results_cannot_certify_verification(result):
    before = dict(result)
    call = ToolCallRecord(name="run_command", arguments={"argv": ["pytest", "-q"]}, result=result)
    checks = harvest_checks([call])
    assert checks[0].status == "unavailable" and checks[0].error
    assert verification_status([call]) == "unavailable"
    assert not harvest_verification_ran([call])
    assert call.result == before


@pytest.mark.parametrize(
    "result,status",
    [
        ({"success": True, "exit_code": 0}, "passed"),
        ({"success": False, "exit_code": 1}, "failed"),
        ({"success": False, "exit_code": -15}, "failed"),
        ({"success": True}, "passed"),
        ({"success": False}, "failed"),
    ],
)
def test_consistent_and_legacy_check_results_keep_existing_meaning(result, status):
    call = ToolCallRecord(name="run_command", arguments={"argv": ["pytest", "-q"]}, result=result)
    assert verification_status([call]) == status
    assert harvest_checks([call])[0].error is None


@pytest.mark.parametrize(
    "mutating_command",
    [
        "ruff format .",
        "ruff format . -",
        "ruff format - .",
        "ruff format --exclude - .",
        "ruff --isolated format .",
        "ruff -q format .",
        "ruff --color never format .",
        "ruff check --fix .",
        "ruff check --no-fix --fix .",
        "ruff check --fix-only .",
        "ruff check --add-noqa .",
        "ruff check --add-noqa=reason .",
        "ruff check --add-noqa --no-fix .",
        "ruff check --config fix=true .",
        "ruff check --config=fix=true .",
        "ruff check --config fix-only=true --no-fix .",
        "ruff check --config fix=true --no-fix-only .",
        "ruff check --config ruff.toml .",
        "ruff --config fix=true check .",
        "ruff check --fix-only --no-fix .",
        "ruff check @args.txt",
    ],
)
def test_mutating_ruff_command_supersedes_earlier_checks(mutating_command):
    pytest_call = ToolCallRecord(
        name="run_command",
        arguments={"argv": ["pytest"]},
        result={"exit_code": 0, "success": True},
    )
    ruff_call = ToolCallRecord(
        name="run_command",
        arguments={"argv": mutating_command.split()},
        result={"exit_code": 0, "success": True},
    )
    checks = harvest_checks([pytest_call, ruff_call], required_check=["pytest"])
    assert checks[0].superseded_by_edit is True
    assert verification_status([pytest_call, ruff_call], required_check=["pytest"]) == "stale"


@pytest.mark.parametrize(
    "mutating_command",
    [
        "ruff format .",
        "ruff check --fix-only .",
        "ruff check --add-noqa .",
    ],
)
def test_mutating_non_verification_ruff_makes_unconfigured_status_stale(mutating_command):
    pytest_call = ToolCallRecord(
        name="run_command",
        arguments={"argv": ["pytest"]},
        result={"exit_code": 0, "success": True},
    )
    ruff_call = ToolCallRecord(
        name="run_command",
        arguments={"argv": mutating_command.split()},
        result={"exit_code": 0, "success": True},
    )
    assert verification_status([pytest_call, ruff_call]) == "stale"


def test_ruff_check_fix_supersedes_earlier_pytest_but_still_records_itself():
    pytest_call = ToolCallRecord(
        name="run_command",
        arguments={"argv": ["pytest"]},
        result={"exit_code": 0, "success": True},
    )
    ruff_fix = ToolCallRecord(
        name="run_command",
        arguments={"argv": ["ruff", "check", "--fix", "."]},
        result={"exit_code": 0, "success": True},
    )
    checks = harvest_checks([pytest_call, ruff_fix])
    assert [(c.argv, c.superseded_by_edit, c.status) for c in checks] == [
        (["pytest"], True, "passed"),
        (["ruff", "check", "--fix", "."], False, "passed"),
    ]
    assert verification_status([pytest_call, ruff_fix]) == "passed"


@pytest.mark.parametrize(
    "readonly_command",
    [
        "ruff format --check .",
        "ruff format --diff .",
        "ruff format --help",
        "ruff --isolated format --check .",
        "ruff check .",
        "ruff check --fix --diff .",
        "ruff check --fix --no-fix .",
        "ruff check --fix-only --no-fix-only .",
        "ruff check --config fix=true --no-fix --no-fix-only .",
        "ruff check --no-fix --no-fix-only --config fix-only=true .",
        "ruff check --config fix=true --diff .",
        "ruff check --fix --help",
    ],
)
def test_readonly_ruff_commands_do_not_supersede_earlier_checks(readonly_command):
    pytest_call = ToolCallRecord(
        name="run_command",
        arguments={"argv": ["pytest"]},
        result={"exit_code": 0, "success": True},
    )
    ruff_call = ToolCallRecord(
        name="run_command",
        arguments={"argv": readonly_command.split()},
        result={"exit_code": 0, "success": True},
    )
    checks = harvest_checks([pytest_call, ruff_call], required_check=["pytest"])
    assert checks[0].superseded_by_edit is False
    assert verification_status([pytest_call, ruff_call], required_check=["pytest"]) == "passed"


def test_failed_preflight_ruff_does_not_supersede_but_timeouts_and_partial_errors_do():
    pytest_call = ToolCallRecord(
        name="run_command",
        arguments={"argv": ["pytest"]},
        result={"exit_code": 0, "success": True},
    )
    missing = ToolCallRecord(
        name="run_command",
        arguments={"argv": ["ruff", "format", "."]},
        error="Command not found on PATH: ruff",
    )
    timed_out = ToolCallRecord(
        name="run_command",
        arguments={"argv": ["ruff", "format", "."]},
        error="Command timed out after 120.0s",
    )
    early_timeout = ToolCallRecord(
        name="run_command",
        arguments={"argv": ["ruff", "format", "."]},
        error="Tool 'run_command' reported a timeout before its deadline",
    )
    partial_exit = ToolCallRecord(
        name="run_command",
        arguments={"argv": ["ruff", "format", "a.py", "missing.py"]},
        result={"exit_code": 2, "success": False},
    )
    assert verification_status([pytest_call, missing], required_check=["pytest"]) == "passed"
    assert verification_status([pytest_call, timed_out], required_check=["pytest"]) == "stale"
    assert verification_status([pytest_call, early_timeout], required_check=["pytest"]) == "stale"
    assert verification_status([pytest_call, partial_exit], required_check=["pytest"]) == "stale"


def _check(command: str, exit_code: int) -> ToolCallRecord:
    return ToolCallRecord(
        name="run_command",
        arguments={"argv": command.split()},
        result={"exit_code": exit_code, "success": exit_code == 0},
    )


_EDIT = ToolCallRecord(name="write_file", result={"path": "a.py"})


@pytest.mark.parametrize(
    "calls",
    [
        [_check("pytest -q", 1), _check("ruff check .", 0)],
        [_check("mypy .", 1), _check("pytest -q", 0)],
        [_EDIT, _check("pytest -q", 1), _check("ruff check .", 0), _check("mypy .", 0)],
        [_check("pytest -q", 0), _check("pytest -q", 1), _check("ruff check .", 0)],
    ],
)
def test_passing_check_does_not_hide_another_failure_on_the_same_code(calls):
    assert verification_status(calls) == "failed"
    assert not harvest_verification_ran(calls)


@pytest.mark.parametrize(
    "calls",
    [
        # The same command passed when it was run again.
        [_check("pytest -q", 1), _check("ruff check .", 0), _check("pytest -q", 0)],
        # The code changed after the failure.
        [_check("pytest -q", 1), _EDIT, _check("ruff check .", 0)],
        [_check("ruff check .", 1), _check("ruff check --fix .", 0)],
        # The first command never ran properly, so it found nothing wrong with the code.
        [_check("pytest tests/missing.py", 4), _check("pytest tests", 0)],
        [_check("pytest -k nothing", 5), _check("pytest", 0)],
        [_check("mypy missing.py", 2), _check("mypy .", 0)],
    ],
)
def test_resolved_or_unusable_failure_does_not_block_a_later_pass(calls):
    assert verification_status(calls) == "passed"


def test_failure_outside_the_configured_check_does_not_change_its_result():
    calls = [_check("ruff check .", 1), _check("pytest -q", 0)]
    assert verification_status(calls, required_check=["pytest", "-q"]) == "passed"


@pytest.mark.parametrize(
    "error", ["Tool not executed: token budget exhausted", "Command timed out after 120.0s"]
)
def test_rerun_that_gave_no_result_does_not_clear_a_failure(error):
    rerun = ToolCallRecord(name="run_command", arguments={"argv": ["pytest", "-q"]}, error=error)
    calls = [_check("pytest -q", 1), rerun, _check("ruff check .", 0)]
    assert verification_status(calls) == "failed"


_E902 = "E902 No such file or directory (os error 2)\n--> missing.py:1:1\n\n"
_F401 = "F401 [*] `os` imported but unused\n --> bad.py:1:8\n\n"
_NO_SCRIPT = 'npm error Missing script: "test:run"\nnpm error\n'


@pytest.mark.parametrize(
    "command,stdout,stderr",
    [
        ("ruff check missing.py", _E902 + "Found 1 error.\n", ""),
        ("ruff check missing.py gone.py", _E902 * 2 + "Found 2 errors.\n", ""),
        (
            "ruff check --output-format concise missing.py",
            "missing.py:1:1: E902 No such file or directory (os error 2)\nFound 1 error.\n",
            "",
        ),
        ("npm run test:run", "", _NO_SCRIPT),
        ("npm run test:run", "", _NO_SCRIPT.replace("error", "ERR!")),
    ],
)
def test_command_that_could_not_check_anything_is_unavailable(command, stdout, stderr):
    call = _check(command, 1)
    call.result |= {"stdout": stdout, "stderr": stderr}
    check = harvest_checks([call])[0]
    assert (check.status, check.exit_code) == ("unavailable", 1)
    assert check.error
    assert verification_status([call, _check("pytest -q", 0)]) == "passed"


@pytest.mark.parametrize(
    "command,stdout,stderr",
    [
        ("ruff check missing.py bad.py", _F401 + _E902 + "Found 2 errors.\n", ""),
        ("ruff check bad.py", _F401 + "Found 1 error.\n", ""),
        (
            "ruff check --output-format concise .",
            "E902 .py:1:8: F401 [*] `os` imported but unused\nFound 1 error.\n",
            "",
        ),
        ("pytest -q", _E902 + "Found 1 error.\n", _NO_SCRIPT),
        ("npm run test:run", _NO_SCRIPT, ""),
        # npm prints this header before it runs a script, so the script exists and failed.
        ("npm run test:run", "\n> test:run\n> node test.js\n\n", _NO_SCRIPT),
    ],
)
def test_real_findings_still_fail_when_output_mentions_a_missing_file(command, stdout, stderr):
    call = _check(command, 1)
    call.result |= {"stdout": stdout, "stderr": stderr}
    assert harvest_checks([call])[0].status == "failed"
    assert verification_status([call, _check("mypy .", 0)]) == "failed"


async def test_real_ruff_run_on_a_missing_file_is_unavailable(tmp_path):
    from tools.process import run_process

    result = await run_process(
        ["ruff", "check", "--isolated", "missing.py"],
        cwd=tmp_path,
        timeout_seconds=30,
        output_limit=12000,
    )
    call = _check("ruff check --isolated missing.py", result.exit_code)
    call.result |= {"stdout": result.stdout, "stderr": result.stderr}
    assert harvest_checks([call])[0].status == "unavailable"
