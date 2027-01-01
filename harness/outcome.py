"""Harness-side coding outcome harvesting: edits and verification in tool traces."""

from __future__ import annotations

import logging
import re
import shlex
from typing import Any, NamedTuple

from workspace.npm import npm_test_prefix

from .outcome_types import VerificationStatus
from .state import CheckRecord, ToolCallRecord

log = logging.getLogger(__name__)

EMIT_PLAN_TOOL_NAME = "emit_plan"
WRITE_FILE_TOOL_NAME = "write_file"
REPLACE_TEXT_TOOL_NAME = "replace_text"
EDIT_TOOL_NAMES = frozenset({WRITE_FILE_TOOL_NAME, REPLACE_TEXT_TOOL_NAME})
RUN_COMMAND_TOOL_NAME = "run_command"
PROJECT_CHECK_TOOL_NAME = "run_project_check"


class _CheckOptions(NamedTuple):
    """Options that let a check tool exit 0 without judging the project's code."""

    long: frozenset[str]
    short: str
    # Short options whose value may be attached, so `-kVersion` is not read as `-V`.
    short_with_value: str


_RUFF = _CheckOptions(
    long=frozenset(
        {
            "--help",
            "--version",
            "--exit-zero",
            "--show-files",
            "--show-settings",
            "--add-noqa",
            "--fix-only",
            "--diff",
            "--stdin-filename",
            "-",
        }
    ),
    short="hVe",
    short_with_value="o",
)
_PYTEST = _CheckOptions(
    long=frozenset(
        {
            "--help",
            "--version",
            "--co",
            "--collect-only",
            "--collectonly",
            "--cache-show",
            "--fixtures",
            "--funcargs",
            "--fixtures-per-test",
            "--markers",
            "--setup-only",
            "--setuponly",
            "--setup-plan",
            "--setupplan",
        }
    ),
    short="hV",
    short_with_value="kmrWcpon",
)
_MYPY = _CheckOptions(
    long=frozenset({"--help", "--version", "--command", "--dump-graph", "--shadow-file"}),
    short="hVc",
    short_with_value="Omp",
)


def _ruff_ignores_all(value: str) -> bool:
    return any(code.strip() == "ALL" for code in value.split(","))


def _pytest_override_skips_checking(value: str, depth: int) -> bool:
    key, sep, raw = value.partition("=")
    if not sep or key.strip() != "addopts":
        return False
    if depth >= 3:
        return True
    try:
        nested = shlex.split(raw)
    except ValueError:
        return True
    return _skips_checking(nested, _PYTEST, _depth=depth + 1)


def _skips_checking(args: list[str], options: _CheckOptions, *, _depth: int = 0) -> bool:
    for i, arg in enumerate(args):
        name, has_eq, eq_value = arg.partition("=")
        # All three tools read more options from an `@file`, which is not visible here.
        if name in options.long or arg.startswith("@"):
            return True
        if arg.startswith("--"):
            # mypy accepts any unambiguous abbreviation, such as `--vers`.
            if options is _MYPY and len(name) > 2 and any(o.startswith(name) for o in options.long):
                return True
            if options is _RUFF and name in {"--ignore", "--extend-ignore"}:
                value = eq_value if has_eq else (args[i + 1] if i + 1 < len(args) else "")
                if _ruff_ignores_all(value):
                    return True
            if options is _PYTEST and name == "--override-ini":
                value = eq_value if has_eq else (args[i + 1] if i + 1 < len(args) else "")
                if _pytest_override_skips_checking(value, _depth):
                    return True
        elif arg.startswith("-"):
            for pos, letter in enumerate(arg[1:], start=1):
                if letter in options.short:
                    return True
                if options is _PYTEST and letter == "o":
                    rest = arg[pos + 1 :]
                    value = rest if rest else (args[i + 1] if i + 1 < len(args) else "")
                    if _pytest_override_skips_checking(value, _depth):
                        return True
                    break
                if letter in options.short_with_value:
                    break
    return False


def is_verification_command(argv: list[str]) -> bool:
    """True when argv is an allowlisted invocation that really checks the project."""
    if not argv or any("\r" in token for token in argv):
        return False
    root = argv[0]
    if root == "npm":
        return npm_test_prefix(argv) is not None
    if root == "ruff":
        return argv[1:2] == ["check"] and not _skips_checking(argv[2:], _RUFF)
    if root == "mypy":
        return not _skips_checking(argv[1:], _MYPY)
    if root == "pytest":
        return not _skips_checking(argv[1:], _PYTEST)
    if root in {"python", "python3"} and argv[1:3] == ["-m", "pytest"]:
        return not _skips_checking(argv[3:], _PYTEST)
    return False


def harvest_files_touched(tool_calls: list[ToolCallRecord]) -> list[str]:
    """Repo-relative paths successfully written this turn, in call order."""
    touched: list[str] = []
    seen: set[str] = set()
    for call in tool_calls:
        if call.name not in EDIT_TOOL_NAMES or call.error is not None:
            continue
        result = call.result
        if not isinstance(result, dict):
            continue
        path = result.get("path")
        if isinstance(path, str) and path and path not in seen:
            seen.add(path)
            touched.append(path)
    log.info("outcome_harvest files_touched=%d", len(touched))
    return touched


def harvest_patch_summary(tool_calls: list[ToolCallRecord]) -> list[str]:
    """One-line summaries for each successful file edit this turn."""
    summaries: list[str] = []
    for call in tool_calls:
        if call.name not in EDIT_TOOL_NAMES or call.error is not None:
            continue
        result = call.result
        if not isinstance(result, dict):
            continue
        path = result.get("path")
        bytes_written = result.get("bytes_written")
        if not isinstance(path, str) or not path:
            continue
        if call.name == REPLACE_TEXT_TOOL_NAME:
            summaries.append(f"{path} (replaced 1 text span)")
        elif type(bytes_written) is int and bytes_written >= 0:
            summaries.append(f"{path} ({bytes_written} bytes written)")
        else:
            summaries.append(path)
    log.info("outcome_harvest patch_summary=%d", len(summaries))
    return summaries


def _has_help_or_version(args: list[str]) -> bool:
    for arg in args:
        name = arg.partition("=")[0]
        if name in {"--help", "--version"}:
            return True
        if arg.startswith("-") and not arg.startswith("--"):
            for letter in arg[1:]:
                if letter in "hV":
                    return True
                if letter == "o":
                    break
    return False


def _ruff_subcommand_and_args(argv: list[str]) -> tuple[str | None, list[str]]:
    """Locate the Ruff subcommand even when global flags precede it."""
    if len(argv) < 2 or argv[0] != "ruff":
        return None, []
    i = 1
    global_args: list[str] = []
    while i < len(argv):
        token = argv[i]
        if token in {"--config", "--color"}:
            global_args.append(token)
            if i + 1 < len(argv):
                global_args.append(argv[i + 1])
                i += 2
            else:
                i += 1
            continue
        if token.startswith("-"):
            global_args.append(token)
            i += 1
            continue
        return token, [*global_args, *argv[i + 1 :]]
    return None, global_args


def _command_may_have_mutated(argv: list[str]) -> bool:
    """True when an allowlisted command can rewrite source files in place."""
    subcommand, args = _ruff_subcommand_and_args(argv)
    if subcommand not in {"format", "check"}:
        return False
    if _has_help_or_version(args):
        return False
    names = {arg.partition("=")[0] for arg in args}
    if subcommand == "format":
        return not (names & {"--check", "--diff"})
    if "--diff" in names:
        return False
    if "--add-noqa" in names or any(arg.startswith("@") for arg in args):
        return True
    fix_flag: bool | None = None
    fix_only_flag: bool | None = None
    has_config = False
    for arg in args:
        name = arg.partition("=")[0]
        if name == "--fix":
            fix_flag = True
        elif name == "--no-fix":
            fix_flag = False
        elif name == "--fix-only":
            fix_only_flag = True
        elif name == "--no-fix-only":
            fix_only_flag = False
        elif name == "--config":
            has_config = True
    if fix_flag is True or fix_only_flag is True:
        return True
    if has_config:
        # --no-fix does not cancel config fix-only=true, and --no-fix-only does not cancel fix=true.
        return not (fix_flag is False and fix_only_flag is False)
    return False


def _may_have_mutated(call: ToolCallRecord, *, required_check: list[str] | None = None) -> bool:
    if call.name in EDIT_TOOL_NAMES and call.error is None and isinstance(call.result, dict):
        return True
    if call.interrupted and call.name in {
        *EDIT_TOOL_NAMES,
        RUN_COMMAND_TOOL_NAME,
        PROJECT_CHECK_TOOL_NAME,
    }:
        return True
    if call.name not in {RUN_COMMAND_TOOL_NAME, PROJECT_CHECK_TOOL_NAME}:
        return False
    if call.error is not None:
        lowered = call.error.lower()
        if "timed out" not in lowered and "timeout" not in lowered:
            return False
    result = call.result if isinstance(call.result, dict) else {}
    argv = (
        (result.get("argv") if call.error is None else required_check)
        if call.name == PROJECT_CHECK_TOOL_NAME
        else call.arguments.get("argv")
    )
    if not isinstance(argv, list) or not all(isinstance(token, str) for token in argv):
        return False
    return _command_may_have_mutated(argv)


def _checked_nothing(argv: list[str], result: dict[str, Any]) -> bool:
    """True when ruff or npm exited 1 because the command was wrong, not the code.

    pytest and mypy use other exit codes for this.
    """
    if result.get("exit_code") != 1:
        return False
    if argv[0] == "ruff":
        output = str(result.get("stdout", ""))
        found = re.search(r"^Found (\d+) errors?", output, re.MULTILINE)
        unreadable = re.findall(r"^(?:.*:\d+:\d+: )?E902 .*\(os error \d+\)$", output, re.MULTILINE)
        return found is not None and len(unreadable) == int(found[1])
    if argv[0] == "npm":
        # npm prints a header to stdout before it runs a script, so output there means it ran.
        ran = bool(str(result.get("stdout", "")).strip())
        stderr = str(result.get("stderr", ""))
        return not ran and re.match(r"npm (?:error|ERR!) Missing script:", stderr) is not None
    return False


def harvest_checks(
    tool_calls: list[ToolCallRecord], *, required_check: list[str] | None = None
) -> list[CheckRecord]:
    """List observed verification attempts; a later edit supersedes earlier evidence."""
    checks: list[CheckRecord] = []
    for call in tool_calls:
        if _may_have_mutated(call, required_check=required_check):
            for check in checks:
                check.superseded_by_edit = True
            if call.name in EDIT_TOOL_NAMES:
                continue
        result = call.result if isinstance(call.result, dict) else {}
        argv = (
            (result.get("argv") if call.error is None else required_check)
            if call.name == PROJECT_CHECK_TOOL_NAME
            else call.arguments.get("argv")
        )
        if call.name not in {RUN_COMMAND_TOOL_NAME, PROJECT_CHECK_TOOL_NAME} or not isinstance(
            argv, list
        ):
            continue
        if not all(isinstance(token, str) for token in argv) or not is_verification_command(argv):
            continue
        result = call.result if isinstance(call.result, dict) else {}
        exit_code = result.get("exit_code")
        valid_exit = isinstance(exit_code, int) and not isinstance(exit_code, bool)
        success = result.get("success")
        error = call.error
        if error is None:
            if exit_code is not None and not valid_exit:
                error = "Check result has a non-integer exit_code."
            elif not isinstance(success, bool):
                error = "Check result has no boolean success flag."
            elif valid_exit and success != (exit_code == 0):
                error = "Check success flag disagrees with exit_code."
            elif _checked_nothing(argv, result):
                error = "Check could not run: a file or script it names is missing or unreadable."
        expected_argv = required_check
        if (
            call.name == PROJECT_CHECK_TOOL_NAME
            and required_check
            and required_check[0] == "python3"
            and call.error is None
        ):
            expected_argv = ["python", *required_check[1:]]
        checks.append(
            CheckRecord(
                argv=argv,
                exit_code=exit_code if valid_exit else None,
                status=(
                    "unavailable"
                    if error is not None
                    else "passed"
                    if result.get("success") is True
                    else "failed"
                ),
                relevant=expected_argv is None or argv == expected_argv,
                error=error,
            )
        )
    return checks


def harvest_tool_errors(tool_calls: list[ToolCallRecord]) -> list[str]:
    """Observed tool errors in call order; later actions may have recovered from them."""
    return [f"{call.name}: {call.error}" for call in tool_calls if call.error is not None]


def harvest_verification_ran(
    tool_calls: list[ToolCallRecord], *, required_check: list[str] | None = None
) -> bool:
    """True when the latest relevant check passed and no other failure still stands."""
    return verification_status(tool_calls, required_check=required_check) == "passed"


def verification_status(
    tool_calls: list[ToolCallRecord], *, required_check: list[str] | None = None
) -> VerificationStatus:
    """Summarize the latest check, unless it is stale or hides a failure on the same code."""
    relevant = [
        check
        for check in harvest_checks(tool_calls, required_check=required_check)
        if check.relevant
    ]
    if not relevant:
        return "not_run"
    latest = relevant[-1]
    if latest.superseded_by_edit:
        return "stale"
    if latest.status == "passed":
        current = {
            tuple(check.argv): check
            for check in relevant
            if not check.superseded_by_edit and check.status != "unavailable"
        }
        # Exit 1 means problems were found. Other codes can mean a mistyped command.
        if any(check.status == "failed" and check.exit_code == 1 for check in current.values()):
            return "failed"
    return latest.status
