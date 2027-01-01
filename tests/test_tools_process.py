from __future__ import annotations

import asyncio
import os
import sys
import time
from pathlib import Path

import pytest

from tools.process import ProcessTimeoutError, command_environment, run_process


def _wait_for_file(path: Path) -> None:
    deadline = time.monotonic() + 0.4
    while not path.exists() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert path.exists(), "child process did not start"


async def test_capture_is_bounded_and_drains_output(tmp_path: Path) -> None:
    result = await run_process(
        [sys.executable, "-c", "import sys; print('x'*100000); print('e'*100000, file=sys.stderr)"],
        cwd=tmp_path,
        timeout_seconds=5,
        output_limit=100,
    )
    assert result.exit_code == 0
    assert result.stdout_truncated and result.stderr_truncated
    assert result.stdout.startswith("x" * 100)
    assert result.stderr.startswith("e" * 100)


async def test_clipped_output_does_not_invent_a_utf8_replacement_character(tmp_path):
    result = await run_process(
        [sys.executable, "-c", "import sys; sys.stdout.buffer.write('AéB'.encode())"],
        cwd=tmp_path,
        timeout_seconds=5,
        output_limit=2,
    )
    assert result.stdout_truncated is True
    assert result.stdout == "A\n...(truncated)"


@pytest.mark.parametrize(
    "output,limit,expected,truncated",
    [
        ("abcdefghij", 10, "abcdefghij", False),
        ("abcdefghijk", 10, "abcde\n...(truncated)\nghijk", True),
        ("abcdefghijk", 5, "abc\n...(truncated)\njk", True),
        ("abc", 1, "a\n...(truncated)\n", True),
        ("abc", 0, "\n...(truncated)\n", True),
        ("", 0, "", False),
        # A two-byte character cut on either side of the gap is dropped, not replaced.
        ("aébbbbbéa", 4, "a\n...(truncated)\na", True),
        # A character that spans the middle of complete output stays whole.
        ("aéb", 4, "aéb", False),
    ],
)
async def test_keep_end_returns_both_ends_within_the_limit(
    tmp_path, output, limit, expected, truncated
):
    result = await run_process(
        [sys.executable, "-c", f"import sys; sys.stdout.buffer.write({output.encode()!r})"],
        cwd=tmp_path,
        timeout_seconds=5,
        output_limit=limit,
        keep_end=True,
    )
    assert (result.stdout, result.stdout_truncated) == (expected, truncated)


async def test_keep_end_follows_output_across_many_reads(tmp_path):
    result = await run_process(
        [sys.executable, "-c", "print('first'); print('x' * 300_000); print('last')"],
        cwd=tmp_path,
        timeout_seconds=5,
        output_limit=1000,
        keep_end=True,
    )
    assert result.stdout.startswith("first\n") and result.stdout.endswith("x\nlast\n")
    assert len(result.stdout) == 1000 + len("\n...(truncated)\n")


@pytest.mark.skipif(sys.platform == "win32", reason="process group termination is POSIX-only")
@pytest.mark.parametrize("cancel", [False, True])
async def test_timeout_or_cancellation_kills_child_processes(
    tmp_path: Path,
    cancel: bool,
) -> None:
    started = tmp_path / "child-started"
    marker = tmp_path / "child-survived"
    child = tmp_path / "child.py"
    child.write_text(
        "import pathlib, sys, time\n"
        "pathlib.Path(sys.argv[1]).write_text('started')\n"
        "time.sleep(0.8)\n"
        "pathlib.Path(sys.argv[2]).write_text('bad')\n",
        encoding="utf-8",
    )
    parent = tmp_path / "parent.py"
    parent.write_text(
        "import subprocess, sys, time\n"
        "subprocess.Popen([sys.executable, *sys.argv[1:]])\n"
        "time.sleep(20)\n",
        encoding="utf-8",
    )
    task = asyncio.create_task(
        run_process(
            [sys.executable, str(parent), str(child), str(started), str(marker)],
            cwd=tmp_path,
            timeout_seconds=0.5 if not cancel else 10,
            output_limit=1024,
        )
    )
    await asyncio.to_thread(_wait_for_file, started)
    if cancel:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    else:
        with pytest.raises(ProcessTimeoutError, match="timed out"):
            await task
    await asyncio.sleep(0.85)
    assert not marker.exists()


async def _time_out(tmp_path: Path, code: str, **options) -> ProcessTimeoutError:
    with pytest.raises(ProcessTimeoutError, match=r"^Command timed out after 1s$") as caught:
        await run_process(
            [sys.executable, "-u", "-c", code],
            cwd=tmp_path,
            timeout_seconds=1,
            output_limit=1000,
            **options,
        )
    return caught.value


async def test_timeout_keeps_what_the_command_had_printed(tmp_path):
    error = await _time_out(
        tmp_path,
        "import sys, time; print('out'); print('err', file=sys.stderr); time.sleep(30)",
    )
    assert (error.stdout, error.stderr) == ("out\n", "err\n")


@pytest.mark.skipif(sys.platform == "win32", reason="process group signals are POSIX-only")
async def test_timeout_can_interrupt_first_so_a_command_reports_where_it_was(tmp_path):
    code = (
        "import time\n"
        "try:\n    time.sleep(30)\n"
        "except KeyboardInterrupt:\n    print('stuck in sleep')\n"
    )
    assert (await _time_out(tmp_path, code)).stdout == ""
    assert (await _time_out(tmp_path, code, interrupt_first=True)).stdout == "stuck in sleep\n"


@pytest.mark.skipif(sys.platform == "win32", reason="process group signals are POSIX-only")
async def test_timeout_still_ends_a_command_that_ignores_signals(tmp_path):
    started = time.monotonic()
    error = await _time_out(
        tmp_path,
        "import os, signal, time\n"
        "signal.signal(signal.SIGINT, signal.SIG_IGN)\n"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        "print(os.getpid())\n"
        "time.sleep(30)\n",
        interrupt_first=True,
    )
    assert time.monotonic() - started < 5
    with pytest.raises(ProcessLookupError):
        os.kill(int(error.stdout), 0)


@pytest.mark.skipif(sys.platform == "win32", reason="sessions are POSIX-only")
@pytest.mark.parametrize("ignored", ["", "SIGINT SIGTERM"])
async def test_timeout_does_not_wait_for_a_detached_child_that_holds_the_output(tmp_path, ignored):
    open_before = len(os.listdir("/dev/fd"))
    started = time.monotonic()
    error = await _time_out(
        tmp_path,
        "import signal, subprocess, sys, time\n"
        f"for name in {ignored!r}.split():\n"
        "    signal.signal(getattr(signal, name), signal.SIG_IGN)\n"
        "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(8)'],"
        " start_new_session=True)\n"
        "print('parent')\n"
        "time.sleep(30)\n",
        interrupt_first=True,
    )
    assert time.monotonic() - started < 5
    assert error.stdout == "parent\n"
    await asyncio.sleep(0.05)
    assert len(os.listdir("/dev/fd")) <= open_before


@pytest.mark.parametrize(
    "deadline_seconds,limit", [(0, 4), (float("nan"), 4), (True, 4), (1, -1), (1, True)]
)
async def test_invalid_execution_limits_refuse_before_spawn(
    tmp_path, monkeypatch, deadline_seconds, limit
):
    async def unexpected(*args, **kwargs):
        pytest.fail("invalid bounds reached subprocess creation")

    monkeypatch.setattr("tools.process.asyncio.create_subprocess_exec", unexpected)
    with pytest.raises(ValueError, match="Process"):
        await run_process(
            ["fixture"], cwd=tmp_path, timeout_seconds=deadline_seconds, output_limit=limit
        )


def test_command_environment_requires_explicit_extra_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "secret")
    assert "ANTHROPIC_API_KEY" not in command_environment()
    assert command_environment({"PROJECT_FLAG": "yes"})["PROJECT_FLAG"] == "yes"


async def test_subprocess_receives_only_selected_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "secret")
    result = await run_process(
        [
            sys.executable,
            "-c",
            "import os; print(os.getenv('ANTHROPIC_API_KEY'), os.getenv('PROJECT_FLAG'))",
        ],
        cwd=tmp_path,
        timeout_seconds=5,
        output_limit=100,
        env={"PROJECT_FLAG": "yes"},
    )
    assert result.stdout.strip() == "None yes"


@pytest.mark.parametrize("timeout_first", [False, True], ids=["cancel", "timeout"])
async def test_cancellation_waits_for_owned_process_cleanup(tmp_path, monkeypatch, timeout_first):
    import tools.process as processes

    entered = asyncio.Event()
    release = asyncio.Event()
    settled = asyncio.Event()
    original = processes._stop_tree
    owned = []

    async def held_cleanup(process):
        owned.append(process)
        entered.set()
        await release.wait()
        await original(process)
        settled.set()

    monkeypatch.setattr(processes, "_stop_tree", held_cleanup)
    marker = tmp_path / "started"
    task = asyncio.create_task(
        run_process(
            [
                sys.executable,
                "-c",
                "import pathlib,time; pathlib.Path('started').touch(); time.sleep(30)",
            ],
            cwd=tmp_path,
            timeout_seconds=1 if timeout_first else 60,
            output_limit=100,
        )
    )
    try:
        await asyncio.to_thread(_wait_for_file, marker)
        if not timeout_first:
            task.cancel()
        await asyncio.wait_for(entered.wait(), timeout=2)
        task.cancel()
        await asyncio.sleep(0)
        assert not task.done()
    finally:
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        # Ensure the test itself never leaves its child alive on the old behavior.
        if not settled.is_set():
            for process in owned:
                await original(process)
    assert settled.is_set()
    assert all(process.returncode is not None for process in owned)


async def test_reader_failure_settles_owned_process_before_return(tmp_path, monkeypatch):
    import tools.process as processes

    create = asyncio.create_subprocess_exec
    started = []

    async def capture(*args, **kwargs):
        child = await create(*args, **kwargs)
        started.append(child)
        return child

    async def failed_reader(*_args, **_kwargs):
        raise OSError("fixture reader failed")

    monkeypatch.setattr(processes.asyncio, "create_subprocess_exec", capture)
    monkeypatch.setattr(processes, "_read_limited", failed_reader)
    try:
        with pytest.raises(OSError, match="fixture reader failed"):
            await run_process(
                [sys.executable, "-c", "import time; time.sleep(15)"],
                cwd=tmp_path,
                timeout_seconds=5,
                output_limit=100,
            )
        assert started and started[0].returncode is not None
    finally:
        for child in started:
            if child.returncode is None:
                await processes._stop_tree(child)
