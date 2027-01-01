"""Code exploration and editing tools bound to a workspace.

Each tool resolves paths under the workspace root, logs invocations, and returns
structured results (repo-relative paths, line numbers) for downstream grounding.
"""

from __future__ import annotations

import ast
import asyncio
import difflib
import hashlib
import io
import itertools
import json
import logging
import os
import re
import shutil
import stat
import tempfile
import threading
import tokenize
from collections import Counter
from collections.abc import Callable, Iterator, Mapping
from contextlib import suppress
from io import BytesIO, StringIO
from pathlib import Path, PurePosixPath
from typing import Any, BinaryIO
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator

from workspace import Workspace, WorkspaceError
from workspace.npm import npm_test_prefix

from .base import Tool, ToolError
from .process import ProcessResult, ProcessTimeoutError, command_environment, run_process
from .registry import ToolRegistry

log = logging.getLogger(__name__)

MAX_READ_BYTES = 256_000
MAX_READ_LINES = 500
MAX_READ_SCAN_BYTES = 16_000_000
MAX_GREP_HITS = 100
MAX_GLOB_STARS = 4
MAX_LIST_ENTRIES = 200
MAX_TREE_ENTRIES = 300
MAX_COUNTED_ENTRIES = 50_000
GREP_TIMEOUT_S = 10.0
GIT_TIMEOUT_S = 15.0
RUN_COMMAND_TIMEOUT_S = 120.0
MAX_WRITE_BYTES = 512_000
MAX_COMMAND_OUTPUT_CHARS = 32_000
MAX_TIMEOUT_OUTPUT_CHARS = 4_000
MAX_GREP_OUTPUT_BYTES = 2_000_000
MAX_GREP_FILE_BYTES = 2_000_000
MAX_GREP_SCAN_BYTES = 16_000_000
MAX_RANKED_PATHS = 5
MAX_MISMATCH_EXCERPT_CHARS = 4_000
MAX_REPORTED_MATCH_LINES = 10
PYTHON_SUFFIXES = frozenset({".py", ".pyi"})

ALLOWED_ROOT_COMMANDS = frozenset({"pytest", "ruff", "mypy", "git", "python", "python3", "npm"})
ALLOWED_GIT_SUBCOMMANDS = frozenset({"diff", "status", "show"})


class ReadFileInput(BaseModel):
    path: str = Field(..., min_length=1, description="Repo-relative file path.")
    start_line: int | None = Field(
        default=None,
        ge=1,
        description="1-indexed start line (inclusive). Defaults to 1.",
    )
    end_line: int | None = Field(
        default=None,
        ge=1,
        description="1-indexed end line (inclusive). Defaults to file end.",
    )


class GrepRepoInput(BaseModel):
    pattern: str = Field(..., min_length=1, description="Regex pattern to search for.")
    path: str = Field(default=".", description="Repo-relative file or directory to search.")
    glob: str | None = Field(
        default=None,
        description=(
            "Optional file filter: '*.py' matches names in any folder; "
            "'src/**/*.py' matches paths from the workspace root."
        ),
    )


class ListDirInput(BaseModel):
    path: str = Field(default=".", description="Repo-relative directory path.")


class TreeInput(BaseModel):
    path: str = Field(default=".", description="Repo-relative directory path.")
    depth: int = Field(default=2, ge=1, le=6, description="Maximum directory depth.")


class GitDiffInput(BaseModel):
    path: str | None = Field(
        default=None,
        description="Optional repo-relative path to limit the diff.",
    )


class GitStatusInput(BaseModel):
    pass


class WriteFileInput(BaseModel):
    path: str = Field(..., min_length=1, description="Repo-relative file path to write.")
    content: str = Field(..., description="Full file contents (UTF-8).")


class ReplaceTextInput(BaseModel):
    path: str = Field(..., min_length=1, description="Repo-relative existing file path.")
    old_text: str = Field(
        ...,
        min_length=1,
        description=(
            "Exact text copied from read_file, including line breaks and indentation. "
            "Encode as a JSON string once; do not add an extra layer of escaping."
        ),
        examples=["value = 1\nprint(value)\n"],
    )
    new_text: str = Field(
        ...,
        description=(
            "Replacement text; empty string deletes the match. Encode as a JSON string "
            "once, preserving intended line breaks and literal source escapes."
        ),
        examples=["value = 2\nprint(value)\n"],
    )
    expected_sha256: str = Field(
        ...,
        pattern=r"^[0-9a-f]{64}$",
        description="Whole-file SHA-256 from read_file. Refuses edits after the file changes.",
    )

    @field_validator("expected_sha256", mode="before")
    @classmethod
    def explain_invalid_hash(cls, value: object) -> object:
        if isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is None:
            raise ValueError(
                "expected_sha256 must contain exactly 64 lowercase hexadecimal characters. "
                "Copy the complete sha256 from the latest read_file result; read the file "
                "again if needed. Do not shorten, pad or reconstruct the hash. "
                "No edit was applied; arguments were not rewritten."
            )
        return value


class ProjectCheckInput(BaseModel):
    model_config = ConfigDict(extra="forbid")


class RunCommandInput(BaseModel):
    argv: list[str] = Field(
        ...,
        min_length=1,
        description=(
            "Command argv list, e.g. ['pytest', 'test_calc.py']. First token must be "
            "allowlisted (pytest, ruff, mypy, git, python -m pytest, python3 -m pytest, "
            "npm [--prefix <repo-relative-dir>] run test:run [-- <test args>])."
        ),
    )

    @field_validator("argv", mode="before")
    @classmethod
    def reject_string_argv(cls, value: object) -> object:
        if isinstance(value, str):
            raise ValueError(
                "Resend argv as a JSON array of separate strings, not a quoted array "
                'or shell command. Example: {"argv": ["python", "-m", "pytest"]}. '
                "Use the configured project check's exact tokens when provided."
            )
        return value


class EmitPlanInput(BaseModel):
    steps: list[str] = Field(
        ...,
        min_length=1,
        description="Ordered steps for a useful plan or a configured planning requirement.",
    )
    summary: str | None = Field(
        default=None,
        description="Optional one-line goal for the turn.",
    )


def _workspace_error(exc: WorkspaceError) -> ToolError:
    return ToolError(str(exc))


def _open_regular_file(target: Path) -> BinaryIO:
    """Reject final-component swaps to links/devices; parent path races remain."""
    descriptor = os.open(
        target, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    )
    try:
        stream = os.fdopen(descriptor, "rb")
    except BaseException:
        os.close(descriptor)
        raise
    try:
        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
            raise ToolError("File is no longer a regular file; inspect the path again.")
    except BaseException:
        stream.close()
        raise
    return stream


def _read_replace_file(target: Path) -> tuple[bytes, int]:
    """Bound both exact-edit hashes and reject final-component special-file swaps."""
    with _open_regular_file(target) as stream:
        raw = stream.read(MAX_READ_SCAN_BYTES + 1)
        mode = stat.S_IMODE(os.fstat(stream.fileno()).st_mode)
    if len(raw) > MAX_READ_SCAN_BYTES:
        raise ToolError(
            f"replace_text whole-file scan exceeds {MAX_READ_SCAN_BYTES} bytes; "
            "no complete edit precondition is available. Choose a smaller file; "
            "a narrower replacement cannot reduce this whole-file scan."
        )
    return raw, mode


def _atomic_write_file(target: Path, content: bytes) -> None:
    """Publish complete content with a same-directory rename, leaving failures intact.

    New files retain the normal 0666/umask creation policy. Existing permission
    bits are copied; inode identity, hard links and other metadata are not preserved.
    This is neither a stale-content guard nor a power-loss durability guarantee.
    """
    mode = stat.S_IMODE(target.stat().st_mode) if target.exists() else None
    temporary = target.parent / f".agent-harness-write-{uuid4().hex}"
    descriptor = os.open(
        temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666 if mode is None else mode & 0o777
    )
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(content)
            stream.flush()
            if mode is not None:
                os.fchmod(stream.fileno(), mode)
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)


def build_code_tools(
    workspace: Workspace,
    *,
    command_env: Mapping[str, str] | None = None,
    inherit_environment: bool = True,
    read_file_default_lines: int = 0,
    project_check_argv: list[str] | None = None,
) -> list[Tool]:
    """Build workspace tools; opt-in replacement requires a stable explicit PATH."""
    if not inherit_environment:
        command_env = command_environment(command_env, inherit_environment=False)
        path = command_env.get("PATH", "")
        if not path or any(not Path(part).is_absolute() for part in path.split(os.pathsep)):
            raise ValueError("Replacement tool environment requires an absolute nonempty PATH")

    if (
        type(read_file_default_lines) is not int
        or not 0 <= read_file_default_lines <= MAX_READ_LINES
    ):
        raise ValueError(
            f"read_file_default_lines must be an integer between 0 and {MAX_READ_LINES}"
        )

    def read_file(args: ReadFileInput) -> dict[str, Any]:
        log.info("code_tool=read_file path=%s", args.path)
        try:
            target = workspace.resolve(args.path, must_exist=True)
        except WorkspaceError as exc:
            raise _workspace_error(exc) from exc
        if not target.is_file():
            raise ToolError(f"Not a file: {args.path}")

        start = args.start_line or 1
        windowed = read_file_default_lines > 0 and args.end_line is None
        requested_end = start + read_file_default_lines - 1 if windowed else args.end_line
        if args.end_line is not None and args.end_line < start:
            raise ToolError("end_line must be >= start_line")

        # Scan the full file for its line count and version hash, retaining only
        # the requested range. A large file can therefore be read in slices.
        digest = hashlib.sha256()
        selected: list[str] = []
        selected_bytes = 0
        exceeded: str | None = None
        total_lines = 0
        scan_bytes = 0
        with _open_regular_file(target) as stream:
            while raw_line := stream.readline(MAX_READ_SCAN_BYTES - scan_bytes + 1):
                scan_bytes += len(raw_line)
                if scan_bytes > MAX_READ_SCAN_BYTES:
                    raise ToolError(
                        f"read_file whole-file scan exceeds {MAX_READ_SCAN_BYTES} bytes; "
                        "no complete hash or line count is available. Choose a smaller file; "
                        "narrowing the line range cannot reduce the whole-file scan."
                    )
                digest.update(raw_line)
                total_lines += 1
                # Past a limit, keep counting so the error can say how long the file is.
                if (
                    exceeded
                    or total_lines < start
                    or (requested_end is not None and total_lines > requested_end)
                ):
                    continue
                if len(selected) >= MAX_READ_LINES:
                    exceeded = f"Line range exceeds {MAX_READ_LINES} lines"
                    continue
                selected_bytes += len(raw_line)
                if selected_bytes > MAX_READ_BYTES:
                    exceeded = f"Selected range exceeds {MAX_READ_BYTES} bytes"
                    continue
                try:
                    line = raw_line.decode("utf-8")
                except UnicodeDecodeError as exc:
                    raise ToolError(
                        f"Selected line {total_lines} is not valid UTF-8; "
                        "read_file cannot return exact text for this range."
                    ) from exc
                selected.append(line)

        if exceeded and not selected:
            raise ToolError(
                f"{exceeded}. Line {start} of {total_lines} is too long for read_file to return."
            )
        if exceeded:
            raise ToolError(
                f"{exceeded}. {args.path} has {total_lines} lines. Read it in parts: call "
                f"read_file with start_line={start} and end_line={start + len(selected) - 1}, "
                "then continue from the next line if needed."
            )
        if total_lines and start > total_lines:
            raise ToolError(f"start_line {start} beyond file length {total_lines}")
        if not total_lines and start != 1:
            raise ToolError(f"start_line {start} beyond file length 0")
        end = min(requested_end or total_lines, total_lines)
        content = "".join(selected)
        # Omit only the selected span's final terminator. Internal terminators
        # are exact source evidence for multiline replace_text preconditions.
        if content.endswith("\n"):
            content = content[:-1]
            if content.endswith("\r"):
                content = content[:-1]
        result: dict[str, Any] = {
            "path": workspace.relative_str(target),
            "start_line": start,
            "end_line": end,
            "content": content,
            "total_lines": total_lines,
            "sha256": digest.hexdigest(),
        }
        if windowed:
            result["read_window"] = {
                "default_lines": read_file_default_lines,
                "has_more": end < total_lines,
                "next_start_line": end + 1 if end < total_lines else None,
            }
        return result

    async def grep_repo(args: GrepRepoInput) -> list[dict[str, Any]]:
        log.info("code_tool=grep_repo pattern=%r path=%s", args.pattern, args.path)
        try:
            target = workspace.resolve(args.path, must_exist=True)
        except WorkspaceError as exc:
            raise _workspace_error(exc) from exc

        if (
            shutil.which("rg")
            if inherit_environment
            else shutil.which(
                "rg", path=command_environment(command_env, inherit_environment=False)["PATH"]
            )
        ):
            return await _grep_ripgrep(
                workspace, target, args.pattern, args.glob, command_env, inherit_environment
            )

        try:
            regex = re.compile(args.pattern)
        except re.error as exc:
            raise ToolError(f"Invalid regex pattern: {exc}") from exc
        # Cancellation cannot interrupt a thread: ask the scan to stop, then let it settle.
        stopped = threading.Event()
        scan = asyncio.create_task(
            asyncio.to_thread(_grep_python, workspace, target, regex, args.glob, stopped)
        )
        try:
            return await asyncio.shield(scan)
        finally:
            stopped.set()
            await asyncio.gather(scan, return_exceptions=True)

    def list_dir(args: ListDirInput) -> list[dict[str, str]]:
        log.info("code_tool=list_dir path=%s", args.path)
        try:
            target = workspace.resolve(args.path, must_exist=True)
        except WorkspaceError as exc:
            raise _workspace_error(exc) from exc
        if not target.is_dir():
            raise ToolError(f"Not a directory: {args.path}")

        entries: list[dict[str, str]] = []
        with os.scandir(target) as children:
            for entry in children:
                child = target / entry.name
                rel = workspace.relative_str(child)
                if workspace.is_ignored(Path(rel)):
                    continue
                kind = _entry_kind(child)
                entries.append({"path": rel, "kind": kind})
                if len(entries) > MAX_LIST_ENTRIES:
                    raise ToolError(
                        f"list_dir exceeded {MAX_LIST_ENTRIES} entries; results are incomplete. "
                        "Choose a narrower directory or use tree with a shallow depth."
                        + _largest_subfolders(workspace, target)
                    )
        return sorted(entries, key=lambda entry: entry["path"])

    def tree(args: TreeInput) -> list[dict[str, str]]:
        log.info("code_tool=tree path=%s depth=%d", args.path, args.depth)
        try:
            target = workspace.resolve(args.path, must_exist=True)
        except WorkspaceError as exc:
            raise _workspace_error(exc) from exc
        if not target.is_dir():
            raise ToolError(f"Not a directory: {args.path}")

        rows: list[dict[str, str]] = []
        for path, kind, depth in _walk_tree(workspace, target, args.depth):
            rows.append({"path": path, "kind": kind, "depth": str(depth)})
            if len(rows) > MAX_TREE_ENTRIES:
                raise ToolError(
                    f"tree exceeded {MAX_TREE_ENTRIES} entries; results are incomplete. "
                    "Narrow the path or reduce the depth." + _largest_subfolders(workspace, target)
                )
        return rows

    async def git_status(_args: GitStatusInput) -> dict[str, str | bool]:
        log.info("code_tool=git_status")
        return await _run_git(
            workspace, ["status", "--porcelain"], command_env, inherit_environment
        )

    async def git_diff(args: GitDiffInput) -> dict[str, str | bool]:
        log.info("code_tool=git_diff path=%s", args.path)
        cmd = ["diff", "--no-color"]
        if args.path is not None:
            try:
                resolved = workspace.resolve(args.path, must_exist=False)
                cmd.append("--")
                cmd.append(f":(literal){workspace.relative_str(resolved)}")
            except WorkspaceError as exc:
                raise _workspace_error(exc) from exc
        return await _run_git(workspace, cmd, command_env, inherit_environment)

    def write_file(args: WriteFileInput) -> dict[str, Any]:
        try:
            encoded = args.content.encode("utf-8")
        except UnicodeEncodeError as exc:
            raise ToolError("write_file requires valid UTF-8 text.") from exc
        log.info("code_tool=write_file path=%s bytes=%d", args.path, len(encoded))
        try:
            target = workspace.resolve(args.path, must_exist=False)
        except WorkspaceError as exc:
            raise _workspace_error(exc) from exc
        if target.is_dir():
            raise ToolError(f"Refusing to write a directory path: {args.path}")

        if len(encoded) > MAX_WRITE_BYTES:
            raise ToolError(f"Content exceeds {MAX_WRITE_BYTES} bytes.")

        if target.exists() and not target.is_file():
            raise ToolError(f"Refusing to replace a non-regular file: {args.path}")
        target.parent.mkdir(parents=True, exist_ok=True)
        _atomic_write_file(target, encoded)
        rel = workspace.relative_str(target)
        return {"path": rel, "bytes_written": len(encoded)}

    def replace_text(args: ReplaceTextInput) -> dict[str, Any]:
        log.info("code_tool=replace_text path=%s", args.path)
        try:
            target = workspace.resolve(args.path, must_exist=True)
        except WorkspaceError as exc:
            raise _workspace_error(exc) from exc
        if not target.is_file():
            raise ToolError(f"Not a file: {args.path}")

        raw, original_mode = _read_replace_file(target)
        current_sha256 = hashlib.sha256(raw).hexdigest()
        if current_sha256 != args.expected_sha256:
            raise ToolError(
                "File changed since read_file; read the file again before replacing text."
            )
        try:
            before = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ToolError(f"File is not valid UTF-8: {args.path}") from exc

        count = before.count(args.old_text)
        if count != 1:
            raise ToolError(_replace_mismatch_error(before, args.old_text, count))
        after = before.replace(args.old_text, args.new_text, 1)
        try:
            encoded = after.encode("utf-8")
        except UnicodeEncodeError as exc:
            raise ToolError("replace_text requires valid UTF-8 replacement text.") from exc
        if len(encoded) > MAX_WRITE_BYTES:
            raise ToolError(f"Result exceeds {MAX_WRITE_BYTES} bytes.")
        if encoded == raw:
            raise ToolError("Replacement would not change the file.")
        if target.suffix in PYTHON_SUFFIXES and "\\n" in args.new_text:
            start = before.index(args.old_text)
            if _adds_literal_newline(before, args.old_text, args.new_text, start):
                raise ToolError(_literal_newline_error(before, args.old_text, args.new_text, start))

        diff_lines = difflib.unified_diff(
            list(StringIO(before, newline="\n")),
            list(StringIO(after, newline="\n")),
            fromfile=f"a/{workspace.relative_str(target)}",
            tofile=f"b/{workspace.relative_str(target)}",
        )
        diff = "".join(
            line if line.endswith("\n") else line + "\n\\ No newline at end of file\n"
            for line in diff_lines
        )
        # Replace atomically so a failed write leaves the existing file intact.
        temporary_path: str | None = None
        try:
            with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as temporary:
                temporary_path = temporary.name
                temporary.write(encoded)
            os.chmod(temporary_path, original_mode)
            # Catch content and permission changes during preparation.
            current_raw, current_mode = _read_replace_file(target)
            if hashlib.sha256(current_raw).hexdigest() != args.expected_sha256:
                raise ToolError("File changed during replacement; read the file again.")
            if current_mode != original_mode:
                raise ToolError("File permissions changed during replacement; inspect and retry.")
            os.replace(temporary_path, target)
            temporary_path = None
        finally:
            if temporary_path is not None:
                os.unlink(temporary_path)

        return {
            "path": workspace.relative_str(target),
            "bytes_written": len(encoded),
            "replacement_count": 1,
            "sha256": hashlib.sha256(encoded).hexdigest(),
            "diff": _truncate_output(diff),
        }

    async def run_command(args: RunCommandInput) -> dict[str, Any]:
        log.info("code_tool=run_command argv=%s", args.argv)
        argv = [str(token) for token in args.argv]
        _validate_command_argv(argv, workspace, project_check_argv)
        if argv[0] == "npm":
            prefix = npm_test_prefix(argv)
            if prefix is None:
                raise ToolError("npm is only allowed as npm [--prefix DIR] run test:run [-- ARGS]")
            directory = workspace.resolve(prefix)
            if not directory.is_dir():
                raise ToolError("npm prefix must be a directory inside the workspace")
        # Use the existing Python execution path, even if PATH has a different python3.
        if argv[0] == "python3":
            argv[0] = "python"
        executable = argv[0]
        if (
            shutil.which(
                executable,
                path=command_environment(command_env, inherit_environment=inherit_environment).get(
                    "PATH"
                ),
            )
            is None
        ):
            raise ToolError(f"Command not found on PATH: {executable}")

        try:
            proc = await run_process(
                argv,
                cwd=workspace.root,
                timeout_seconds=RUN_COMMAND_TIMEOUT_S,
                output_limit=MAX_COMMAND_OUTPUT_CHARS,
                env=command_env,
                inherit_environment=inherit_environment,
                # Test and lint tools print their summary last.
                keep_end=True,
                interrupt_first=True,
            )
        except ProcessTimeoutError as exc:
            output = f"{exc.stdout.strip()}\n{exc.stderr.strip()}".strip()
            if not output:
                raise ToolError(str(exc)) from exc
            raise ToolError(f"{exc}\nLast output:\n{output[-MAX_TIMEOUT_OUTPUT_CHARS:]}") from exc

        return {
            "argv": argv,
            "exit_code": proc.exit_code,
            "stdout": proc.stdout,
            "stderr": proc.stderr,
            "stdout_truncated": proc.stdout_truncated,
            "stderr_truncated": proc.stderr_truncated,
            "success": proc.exit_code == 0,
        }

    def emit_plan(args: EmitPlanInput) -> dict[str, Any]:
        log.info("code_tool=emit_plan steps=%d", len(args.steps))
        cleaned = [step.strip() for step in args.steps if step.strip()]
        if not cleaned:
            raise ToolError("emit_plan requires at least one non-empty step.")
        return {
            "steps": cleaned,
            "summary": args.summary,
            "step_count": len(cleaned),
        }

    return [
        Tool(
            name="read_file",
            description=(
                "Read a UTF-8 text file under the workspace. Returns repo-relative path, "
                "line range, and content. Use before editing or citing code. "
                f"Whole-file hash/line scanning is limited to {MAX_READ_SCAN_BYTES} bytes."
                + (
                    f" Without end_line, returns at most {read_file_default_lines} lines from "
                    "start_line with read_window continuation metadata. Read remaining relevant "
                    "content using next_start_line; an explicit end_line overrides this default "
                    f"within the existing {MAX_READ_LINES}-line limit."
                    if read_file_default_lines
                    else ""
                )
            ),
            input_model=ReadFileInput,
            fn=read_file,
        ),
        Tool(
            name="grep_repo",
            description=(
                "Search the workspace for a regex pattern. Returns matching lines with "
                "repo-relative paths and line numbers, excluding workspace-ignored paths. "
                f"More than {MAX_GREP_HITS} matching lines returns an error; narrow the "
                "path, glob, or pattern and retry."
            ),
            input_model=GrepRepoInput,
            fn=grep_repo,
        ),
        Tool(
            name="list_dir",
            description=(
                "List immediate children of a workspace directory (non-recursive). "
                f"More than {MAX_LIST_ENTRIES} entries returns an explicit limit error. "
                "Symlinks are labeled as leaves."
            ),
            input_model=ListDirInput,
            fn=list_dir,
        ),
        Tool(
            name="tree",
            description=(
                "List files and directories up to the requested depth under a path. "
                f"More than {MAX_TREE_ENTRIES} entries returns an explicit limit error; "
                "narrow the path or depth. Symlinks are leaves, never traversed."
            ),
            input_model=TreeInput,
            fn=tree,
        ),
        Tool(
            name="git_status",
            description="Run `git status --porcelain` in the workspace (read-only).",
            input_model=GitStatusInput,
            fn=git_status,
        ),
        Tool(
            name="git_diff",
            description=(
                "Run `git diff` in the workspace (read-only). Optionally limit to one path."
            ),
            input_model=GitDiffInput,
            fn=git_diff,
        ),
        Tool(
            name="emit_plan",
            description=(
                "Record a structured plan when useful or when configured policy requires one "
                "before editing. Otherwise a plan is optional. No filesystem changes."
            ),
            input_model=EmitPlanInput,
            fn=emit_plan,
        ),
        Tool(
            name="write_file",
            description=(
                "Replace a UTF-8 text file under the workspace with new content. "
                "Creates parent directories as needed. Returns bytes written."
            ),
            input_model=WriteFileInput,
            fn=write_file,
        ),
        Tool(
            name="replace_text",
            description=(
                "Replace one exact text span in an existing UTF-8 file. Read the file first; "
                "pass its sha256 as expected_sha256. Refuses stale or ambiguous matches "
                "and returns the applied diff. Prefer this for small edits."
            ),
            input_model=ReplaceTextInput,
            fn=replace_text,
        ),
        Tool(
            name="run_command",
            description=(
                "Run an allowlisted verification command in the workspace root "
                "(pytest, ruff, mypy, git diff/status/show, python -m pytest, python3 -m pytest, "
                "npm [--prefix <repo-relative-dir>] run test:run [-- <test args>]). "
                "Returns exit_code, stdout, stderr, and success flag."
            ),
            input_model=RunCommandInput,
            fn=run_command,
            timeout_seconds=RUN_COMMAND_TIMEOUT_S + 5.0,
        ),
    ]


def register_code_tools(
    registry: ToolRegistry,
    *,
    workspace: Workspace,
    command_env: Mapping[str, str] | None = None,
    inherit_environment: bool = True,
    read_file_default_lines: int = 0,
) -> None:
    """Register code tools (read, write, verify) on the given registry."""
    for tool in build_code_tools(
        workspace,
        command_env=command_env,
        inherit_environment=inherit_environment,
        read_file_default_lines=read_file_default_lines,
    ):
        registry.register(tool)


def _replace_mismatch_error(text: str, old_text: str, count: int) -> str:
    if count > 1:
        lines = _match_lines(text, old_text)
        return (
            f"Expected exactly one old_text match; found {count}, starting at "
            f"lines {', '.join(map(str, lines))}{', ...' if count > len(lines) else ''}. "
            "Include more surrounding lines in old_text so it matches once."
        )
    # Diagnose only; never use these candidates as edit arguments. Literal source
    # escapes already matched (or were ambiguous) before reaching this branch.
    line_breaks = old_text.replace("\\n", "\n")
    candidates = (
        (line_breaks, "line breaks", "the two characters backslash and n"),
        (old_text.replace('\\"', '"'), "double quotes", "backslash-escaped double quotes"),
        (
            line_breaks.replace('\\"', '"'),
            "line breaks and double quotes",
            "backslash-n and backslash-escaped double quotes",
        ),
    )
    for candidate, expected, supplied in candidates:
        if candidate != old_text and text.count(candidate) == 1:
            return (
                "Expected exactly one old_text match; found 0. old_text contains "
                f"{supplied} where the file has {expected}. Copy old_text exactly from "
                f"read_file content, using real {expected} at those positions. "
                "Check new_text for the same extra layer of JSON escaping. No edit was applied; "
                f"arguments were not rewritten. {_file_excerpt(candidate)}"
            )
    span = _whitespace_only_match(text, old_text)
    if span is not None:
        start, end = span
        first_line = text.count("\n", 0, start) + 1
        last_line = text.count("\n", 0, end - 1) + 1
        return (
            "Expected exactly one old_text match; found 0. old_text differs from "
            f"lines {first_line}-{last_line} only in whitespace. Resend old_text with the "
            "file's indentation, spaces and line breaks, and check new_text for the same "
            f"mistake. No edit was applied. {_file_excerpt(text[start:end])}"
        )
    return (
        "Expected exactly one old_text match; found 0. "
        "Copy old_text exactly from the latest read_file content."
    )


def _file_excerpt(text: str) -> str:
    if len(text) > MAX_MISMATCH_EXCERPT_CHARS:
        return "Read those lines again and copy them exactly."
    return f"The exact file text is:\n{text}"


def _python_syntax_error(source: str) -> SyntaxError | None:
    try:
        ast.parse(source.removeprefix("\ufeff"))
    except SyntaxError as exc:
        return exc
    except (ValueError, RecursionError, MemoryError):
        return SyntaxError("source cannot be parsed")
    return None


def _stray_backslash_span(source: str) -> tuple[int, int] | None:
    """Locate the line where Python reports a backslash outside a string or comment."""
    error = _python_syntax_error(source)
    if error is None or error.lineno is None or "after line continuation" not in error.msg:
        return None
    # Use the line only: the reported column is wrong after a multi-line string.
    lines = _python_lines(source)
    start = sum(map(len, lines[: error.lineno - 1]))
    return start, start + len(lines[error.lineno - 1])


def _python_lines(source: str) -> list[str]:
    # splitlines() would also split on form feeds, which Python does not count.
    return re.split(r"(?<=\n)|(?<=\r)(?!\n)", source)


def _adds_literal_newline(before: str, old_text: str, new_text: str, start: int) -> bool:
    """Tell whether the edit puts a backslash-n outside any string or comment.

    Python's own parser decides, because a backslash-n inside a string is valid code.
    """
    end = start + len(new_text)
    after = before[:start] + new_text + before[start + len(old_text) :]
    stray = _stray_backslash_span(after)
    if stray is None or "\\n" not in after[max(start, stray[0]) : min(end, stray[1])]:
        return False
    existing = _stray_backslash_span(before)
    if existing is None or existing[1] <= start or existing[0] >= start + len(old_text):
        return True
    # The edited line was already broken. Blame the edit only if its backslash-n matters.
    masked = after[:start] + new_text.replace("\\n", "  ") + after[end:]
    return _stray_backslash_span(masked) is None


def _literal_newline_error(before: str, old_text: str, new_text: str, start: int) -> str:
    message = (
        "No edit was applied. new_text contains the two characters backslash and n outside a "
        "string, where Python needs a real line break. Resend the same call with real line "
        "breaks in new_text."
    )
    suggestion = new_text.replace("\\n", "\n")
    corrected = before[:start] + suggestion + before[start + len(old_text) :]
    converted = {
        start + match.start() - index for index, match in enumerate(re.finditer(r"\\n", new_text))
    }
    if len(suggestion) > MAX_MISMATCH_EXCERPT_CHARS or not converted <= _code_line_ends(corrected):
        return message
    return f"{message} new_text with real line breaks is:\n{suggestion}"


def _code_line_ends(source: str) -> set[int]:
    """Return the line breaks that end code, not ones inside a string or after a comment."""
    if _python_syntax_error(source) is not None:
        return set()
    line_starts = [0, *itertools.accumulate(map(len, _python_lines(source)))]
    ends: set[int] = set()
    previous = tokenize.ENCODING
    try:
        for token in tokenize.generate_tokens(io.StringIO(source, newline="").readline):
            if token.type in (tokenize.NEWLINE, tokenize.NL) and previous != tokenize.COMMENT:
                ends.add(line_starts[token.start[0] - 1] + token.start[1])
            previous = token.type
    except (tokenize.TokenError, SyntaxError):
        return set()
    return ends


def _match_lines(text: str, old_text: str) -> list[int]:
    lines: list[int] = []
    position = text.find(old_text)
    while position >= 0 and len(lines) < MAX_REPORTED_MATCH_LINES:
        lines.append(text.count("\n", 0, position) + 1)
        position = text.find(old_text, position + len(old_text))
    return lines


def _whitespace_only_match(text: str, old_text: str) -> tuple[int, int] | None:
    """Locate the only span equal to old_text once all whitespace is ignored."""
    wanted = "".join(old_text.split())
    # A larger file cannot be edited in place, so skip the per-character index.
    if not wanted or len(text) > MAX_WRITE_BYTES:
        return None
    leading = old_text[: len(old_text) - len(old_text.lstrip())]
    trailing = old_text[len(old_text.rstrip()) :]
    if "\n" in leading:
        return None
    offsets = [index for index, char in enumerate(text) if not char.isspace()]
    squeezed = "".join(text.split())
    found = squeezed.find(wanted)
    if found < 0 or squeezed.find(wanted, found + 1) >= 0:
        return None
    start, end = offsets[found], offsets[found + len(wanted) - 1] + 1
    # Include the first line's indentation so the reported text is complete lines.
    line_start = text.rfind("\n", 0, start) + 1
    if not text[line_start:start].strip():
        start = line_start
    # Keep a requested final newline, or resending would leave an extra blank line.
    if "\n" in trailing:
        line_end = text.find("\n", end) + 1 or len(text)
        if text[end:line_end].strip():
            return None
        end = line_end
    return start, end


def _validate_command_argv(
    argv: list[str], workspace: Workspace, project_check_argv: list[str] | None = None
) -> None:
    if not argv:
        raise ToolError("argv must not be empty")
    # Check this before token shape, so multi-line inline code also learns what to run.
    if argv[0] in {"python", "python3"} and argv[1:3] != ["-m", "pytest"]:
        raise ToolError(_blocked_python_error(argv, workspace, project_check_argv))
    for token in argv:
        if not token or "\n" in token or "\r" in token or "\x00" in token:
            raise ToolError("argv tokens must be non-empty single-line strings")

    root = argv[0]
    if root not in ALLOWED_ROOT_COMMANDS:
        raise ToolError(
            f"Command not allowlisted: {root!r}. Allowed: pytest, ruff, mypy, "
            "git diff/status/show, python -m pytest, python3 -m pytest, "
            "npm [--prefix DIR] run test:run [-- ARGS]. "
            "Resend argv as a JSON array of separate strings: the executable and each "
            'argument need separate elements. Example: {"argv": ["python", "-m", "pytest"]}. '
            "Use the configured project check's exact tokens when provided. "
            "No command ran; arguments were not split or rewritten."
        )

    if root == "npm" and npm_test_prefix(argv) is None:
        raise ToolError("npm is only allowed as npm [--prefix DIR] run test:run [-- ARGS]")
    if root == "git" and (len(argv) < 2 or argv[1] not in ALLOWED_GIT_SUBCOMMANDS):
        raise ToolError("git subcommand not allowlisted (diff, status, show)")


def _blocked_python_error(
    argv: list[str], workspace: Workspace, project_check_argv: list[str] | None
) -> str:
    root = argv[0]
    # Only the configured check counts as verification, so never suggest another command.
    suggested = project_check_argv
    purpose = "run the project check"
    if suggested is None:
        purpose = "run the tests"
        tests = [] if "-c" in argv else _existing_test_files(argv[1:], workspace)
        suggested = [root, "-m", "pytest", *tests]
    command = json.dumps({"argv": suggested})
    return (
        f"{root} is only allowed as: {root} -m pytest. Scripts and inline code (-c) are "
        f"blocked. No command ran. To {purpose}, call run_command with exactly: {command}"
    )


def _existing_test_files(tokens: list[str], workspace: Workspace) -> list[str]:
    files: list[str] = []
    for token in tokens:
        name = token.rsplit("/", 1)[-1]
        if not name.endswith(".py") or not (name.startswith("test_") or name.endswith("_test.py")):
            continue
        try:
            target = workspace.resolve(token, must_exist=True)
            relative = workspace.relative_str(target)
            # pytest treats a leading "@" as an argument file and "-" as an option.
            if target.is_file() and re.fullmatch(r"[\w.][\w./-]*", relative):
                files.append(relative)
        except (WorkspaceError, OSError, ValueError, RuntimeError):
            # Python 3.11 and 3.12 raise RuntimeError for a symlink loop.
            continue
    return files


def _truncate_output(text: str) -> str:
    if len(text) <= MAX_COMMAND_OUTPUT_CHARS:
        return text
    return text[:MAX_COMMAND_OUTPUT_CHARS] + "\n...(truncated)"


async def _grep_ripgrep(
    workspace: Workspace,
    target: Path,
    pattern: str,
    glob: str | None,
    command_env: Mapping[str, str] | None,
    inherit_environment: bool = True,
) -> list[dict[str, Any]]:
    scope = []
    if glob:
        scope.append(f"--glob={glob}")
    # Negative globs come last so a caller's positive glob cannot expose ignored
    # workspace components. Workspace ignores are literal names, not rg patterns.
    for name in workspace.ignore_globs:
        escaped = re.sub(r"([\\*?\[\]{}!])", r"\\\1", name)
        scope.append(f"--iglob=!{escaped}")
    scope.extend(["--", pattern, str(target)])

    async def run(*flags: str) -> ProcessResult:
        return await run_process(
            ["rg", "--with-filename", "--null", *flags, *scope],
            cwd=workspace.root,
            timeout_seconds=GREP_TIMEOUT_S,
            output_limit=MAX_GREP_OUTPUT_BYTES,
            env=command_env,
            inherit_environment=inherit_environment,
        )

    async def match_counts() -> Counter[str]:
        # The search output is capped, so exact totals need a separate count.
        try:
            proc = await run("--count")
        except ProcessTimeoutError:
            return Counter()
        if proc.exit_code != 0 or proc.stdout_truncated:
            return Counter()
        return _parse_rg_counts(workspace, proc.stdout)

    try:
        # One extra matching line per file detects overflow without an unbounded
        # result count. The process output cap remains a separate preventive bound.
        proc = await run("--line-number", "--no-heading", f"--max-count={MAX_GREP_HITS + 1}")
    except ProcessTimeoutError as exc:
        raise ToolError(str(exc)) from exc

    if proc.stdout_truncated:
        counts = await match_counts()
        if counts.total() > MAX_GREP_HITS:
            raise _grep_match_limit_error(counts)
        raise ToolError("grep_repo output exceeded limit; narrow the path or glob.")
    if proc.exit_code not in (0, 1):
        raise ToolError(f"rg failed: {proc.stderr.strip() or proc.stdout.strip()}")

    hits: list[dict[str, Any]] = []
    offset = 0
    while offset < len(proc.stdout):
        filename_end = proc.stdout.find("\x00", offset)
        if filename_end < 0:
            break
        # The filename can contain LF, but the match text ends at the next LF.
        line_end = proc.stdout.find("\n", filename_end + 1)
        if line_end < 0:
            line_end = len(proc.stdout)
        parsed = _parse_rg_line(workspace, proc.stdout[offset:line_end].removesuffix("\r"))
        offset = line_end + 1
        if parsed is not None:
            hits.append(parsed)
            if len(hits) > MAX_GREP_HITS:
                raise _grep_match_limit_error(await match_counts())
    return hits


def _parse_rg_counts(workspace: Workspace, stdout: str) -> Counter[str]:
    counts: Counter[str] = Counter()
    # rg --count --null --with-filename: path\0count
    for name, count in re.findall(r"([^\0]+)\0(\d+)\n", stdout):
        # Like a normal result, skip a path that no longer resolves inside the workspace.
        with suppress(ValueError, WorkspaceError):
            counts[workspace.relative_str(workspace.resolve(name))] = int(count)
    return counts


def _parse_rg_line(workspace: Workspace, line: str) -> dict[str, Any] | None:
    # rg --null --with-filename: path\0line:content
    file_path, separator, rest = line.partition("\x00")
    if not separator:
        return None
    line_no, separator, text = rest.partition(":")
    if not separator or not line_no.isdigit():
        return None
    try:
        abs_path = workspace.resolve(file_path)
        rel = workspace.relative_str(abs_path)
    except (ValueError, WorkspaceError):
        return None
    return {"path": rel, "line": int(line_no), "text": text}


def _grep_python(
    workspace: Workspace,
    target: Path,
    regex: re.Pattern[str],
    glob: str | None,
    stopped: threading.Event,
) -> list[dict[str, Any]]:
    # Like ripgrep, search a file that was named directly whatever the filter says.
    selected = (
        _glob_filter(glob, workspace.relative_str(target)) if glob and target.is_dir() else None
    )
    hits: list[dict[str, Any]] = []
    counts: Counter[str] = Counter()
    complete = True
    bytes_read = 0
    for file_path in _iter_files(workspace, target):
        if stopped.is_set():
            break
        if selected and not selected(workspace.relative_str(file_path)):
            continue
        try:
            allowance = min(MAX_GREP_FILE_BYTES, MAX_GREP_SCAN_BYTES - bytes_read)
            with file_path.open("rb") as stream:
                raw = stream.read(allowance + 1)
        except OSError as exc:
            if len(hits) > MAX_GREP_HITS:
                complete = False
                break
            raise ToolError(
                "grep_repo fallback could not read a file; results are incomplete. "
                "Narrow the path or glob and retry."
            ) from exc
        if len(raw) > allowance:
            if len(hits) > MAX_GREP_HITS:
                complete = False
                break
            raise ToolError(
                "grep_repo fallback exceeded its file or total scan byte limit; "
                "results are incomplete. Narrow the path or glob, or install ripgrep."
            )
        bytes_read += len(raw)
        for line_no, raw_line in enumerate(BytesIO(raw), start=1):
            line = raw_line.decode("utf-8", errors="replace")
            if line.endswith("\n"):
                line = line[:-1].removesuffix("\r")
            if regex.search(line):
                path = workspace.relative_str(file_path)
                counts[path] += 1
                # Past the limit, keep counting so the error can name the busiest files.
                if len(hits) <= MAX_GREP_HITS:
                    hits.append({"path": path, "line": line_no, "text": line})
    if len(hits) > MAX_GREP_HITS:
        raise _grep_match_limit_error(counts, complete=complete)
    return hits


def _grep_match_limit_error(counts: Counter[str], *, complete: bool = True) -> ToolError:
    message = (
        f"grep_repo exceeded {MAX_GREP_HITS} matching lines; results are incomplete. "
        "Narrow the path, glob, or pattern and search again."
    )
    if counts:
        so_far = "" if complete else " so far"
        message += f" Most matching lines{so_far}: {_ranked_paths(counts, 'file')}."
    return ToolError(message)


def _ranked_paths(counts: Counter[str], kind: str) -> str:
    ranked = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    parts = [f"{path} ({count})" for path, count in ranked[:MAX_RANKED_PATHS]]
    others = len(ranked) - len(parts)
    if others:
        parts.append(f"and {others} more {kind}{'s' if others > 1 else ''}")
    return ", ".join(parts)


def _largest_subfolders(workspace: Workspace, target: Path) -> str:
    """Say where a listing could narrow, or nothing when the folders cannot all be counted."""
    sizes: Counter[str] = Counter()
    seen = 0
    pending = [(str(target), "")]
    try:
        while pending:
            directory, subfolder = pending.pop()
            with os.scandir(directory) as children:
                for entry in children:
                    if workspace.is_ignored(Path(entry.name)):
                        continue
                    seen += 1
                    if seen > MAX_COUNTED_ENTRIES:
                        return ""
                    if subfolder:
                        sizes[subfolder] += 1
                    if entry.is_dir(follow_symlinks=False):
                        name = subfolder or workspace.relative_str(target / entry.name)
                        sizes[name] += 0
                        pending.append((entry.path, name))
    except OSError:
        return ""
    if not sizes:
        return " There are no subfolders to narrow to."
    return f" Largest subfolders by total entries inside: {_ranked_paths(sizes, 'folder')}."


def _glob_filter(glob: str, searched: str) -> Callable[[str], bool]:
    """Select workspace-relative file paths the way ripgrep's --glob does."""
    pattern = glob.removeprefix("!")
    folders_only = pattern.endswith("/")
    regex = _glob_regex(pattern.removesuffix("/"))
    searched_depth = len(PurePosixPath(searched).parts)

    def selected(path: str) -> bool:
        if glob.startswith("!"):
            # Excluding a folder excludes everything inside it, except the folder being searched.
            file = PurePosixPath(path)
            inner = len(file.parts) - 1 - searched_depth
            folders = [str(parent) for parent in file.parents[:inner]]
            return not any(map(regex.fullmatch, folders if folders_only else [path, *folders]))
        return not folders_only and regex.fullmatch(path) is not None

    return selected


def _glob_regex(pattern: str) -> re.Pattern[str]:
    # Without a slash the pattern applies to names in any folder.
    rest = pattern.removeprefix("/") if "/" in pattern else f"**/{pattern}"
    regex = ""
    stars = 0
    # For each open brace: whether it began a path part, stars before it, most stars inside it.
    groups: list[tuple[bool, int, int]] = []
    at_start = True
    while rest:
        size = 1
        starts_part = False
        if at_start and (folders := re.match(r"(?:\*\*/)+", rest)):
            regex, size = regex + "(?:.*/)?", folders.end()
        elif at_start and re.match(r"\*\*(?:[,}]|$)" if groups else r"\*\*$", rest):
            regex, size = regex + ".+", 2
        elif rest[0] == "*":
            # Every extra star multiplies the time a near miss takes, so a run counts as one.
            stars += 1
            if stars > MAX_GLOB_STARS:
                raise ToolError(
                    f"Invalid glob pattern: use at most {MAX_GLOB_STARS} * wildcards, "
                    "or search without a glob"
                )
            regex, size = regex + "[^/]*", len(rest) - len(rest.lstrip("*"))
        elif rest[0] == "?":
            regex += "[^/]"
        elif characters := re.match(r"\[([!^]?+)(\][^\]]*|[^\]]+)\]", rest):
            negated, members = characters.groups()
            members = re.sub(r"([\\\[\]^&~|])", r"\\\1", members)
            regex += f"[{'^' if negated else ''}{members}]"
            size = characters.end()
        elif rest[0] == "{":
            regex += "(?:"
            groups.append((at_start, stars, stars))
            starts_part = at_start
        elif rest[0] == "}" and groups:
            regex += ")"
            stars = max(stars, groups.pop()[2])
        elif rest[0] == "," and groups:
            regex += "|"
            starts_part, before, most = groups[-1]
            groups[-1] = (starts_part, before, max(most, stars))
            stars = before
        elif rest[0] in "[}" or rest == "\\":
            raise ToolError(f"Invalid glob pattern: unmatched {rest[0]!r} in {pattern!r}")
        elif rest[0] == "\\":
            regex, size = regex + re.escape(rest[1]), 2
        else:
            regex += re.escape(rest[0])
        at_start = starts_part or rest[size - 1] == "/"
        rest = rest[size:]
    if groups:
        raise ToolError(f"Invalid glob pattern: unmatched '{{' in {pattern!r}")
    try:
        return re.compile(regex, re.DOTALL)
    except re.error as exc:
        raise ToolError(f"Invalid glob pattern: {exc}") from exc


def _iter_files(workspace: Workspace, target: Path) -> Iterator[Path]:
    if target.is_file():
        yield target
        return
    for parent, directories, files in os.walk(target, followlinks=False):
        current = Path(parent)
        directories[:] = sorted(
            name
            for name in directories
            if not workspace.is_ignored((current / name).relative_to(workspace.root))
            and not (current / name).is_symlink()
        )
        for name in sorted(files):
            candidate = current / name
            if candidate.is_symlink():
                continue
            try:
                path = workspace.resolve(str(candidate))
            except WorkspaceError:
                continue
            if path.is_file():
                yield path


def _entry_kind(path: Path) -> str:
    if path.is_symlink():
        return "symlink"
    return "dir" if path.is_dir() else "file"


def _walk_tree(
    workspace: Workspace,
    target: Path,
    max_depth: int,
) -> Iterator[tuple[str, str, int]]:
    root_depth = len(target.relative_to(workspace.root).parts)

    def _walk(current: Path, depth: int) -> Iterator[tuple[str, str, int]]:
        rel_depth = len(current.relative_to(workspace.root).parts) - root_depth
        if rel_depth > max_depth:
            return
        rel = workspace.relative_str(current)
        kind = _entry_kind(current)
        yield rel, kind, rel_depth
        if kind == "dir" and rel_depth < max_depth:
            for child in sorted(current.iterdir(), key=lambda p: p.name):
                child_rel = child.relative_to(workspace.root)
                if workspace.is_ignored(child_rel):
                    continue
                yield from _walk(child, depth + 1)

    yield from _walk(target, 0)


async def _run_git(
    workspace: Workspace,
    git_args: list[str],
    command_env: Mapping[str, str] | None,
    inherit_environment: bool = True,
) -> dict[str, str | bool]:
    git_dir = workspace.root / ".git"
    if not git_dir.exists():
        raise ToolError("Not a git repository (no .git directory in workspace root).")

    cmd = ["git", "-C", str(workspace.root), *git_args]
    try:
        proc = await run_process(
            cmd,
            cwd=workspace.root,
            timeout_seconds=GIT_TIMEOUT_S,
            output_limit=MAX_COMMAND_OUTPUT_CHARS,
            env=command_env,
            inherit_environment=inherit_environment,
        )
    except ProcessTimeoutError as exc:
        raise ToolError(str(exc)) from exc

    if proc.exit_code not in (0, 1):
        raise ToolError(f"git failed: {proc.stderr.strip() or proc.stdout.strip()}")

    return {
        "stdout": proc.stdout,
        "stderr": proc.stderr,
        "stdout_truncated": proc.stdout_truncated,
        "stderr_truncated": proc.stderr_truncated,
    }
