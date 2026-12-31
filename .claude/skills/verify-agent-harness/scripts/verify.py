#!/usr/bin/env -S uv run --quiet --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["playwright==1.66.1"]
# ///
"""Launch, check, drive, and tear down one disposable agent-harness instance."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from collections.abc import Callable
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[4]
# Fixed rather than $TMPDIR, which differs between agent shells and would hide live runs.
RUNS = Path("/tmp").resolve() / "agent-harness-verify"
RUNTIME = ["api", "cli", "harness", "memory", "providers", "tools", "ui", "workspace"]
RUNTIME += ["pyproject.toml", "uv.lock"]
FIXTURE = ROOT / "tests/fixtures/tiny_repo"
STUB_MODEL = "verify-stub"
PANEL_TITLE = "agent-harness — panel"
UI_TIMEOUT_MS = 15_000
HOLD_SECONDS = 45


def fail(message: str) -> None:
    raise SystemExit(f"FAIL {message}")


def call(name: str, **arguments: Any) -> dict[str, Any]:
    return {"tool": name, "arguments": arguments}


def fix_divide(results: list[str]) -> dict[str, Any] | str:
    if not results:
        return call("read_file", path="calc.py")
    if len(results) == 1:
        return call(
            "replace_text",
            path="calc.py",
            old_text=(
                "    return 0.0  # intentional bug — Phase 4 e2e tests fix with write_file + pytest"
            ),
            new_text="    return a / b",
            expected_sha256=json.loads(results[0])["sha256"],
        )
    if len(results) == 2:
        return call("run_command", argv=["python", "-m", "pytest", "-q"])
    return f"Stub finished: pytest exited {json.loads(results[2])['exit_code']}."


def misquote_divide(results: list[str]) -> dict[str, Any] | str:
    if not results:
        return call("read_file", path="calc.py")
    edit = {"path": "calc.py", "expected_sha256": json.loads(results[0])["sha256"]}
    if len(results) == 1:
        misquoted = (
            "def divide(a: int, b: int) -> float:\n"
            "return 0.0  # intentional bug — Phase 4 e2e tests fix with write_file + pytest"
        )
        return call("replace_text", old_text=misquoted, new_text="unused", **edit)
    if len(results) == 2:
        exact = json.loads(results[1]).split("The exact file text is:\n")[1]
        fixed = exact.partition("return")[0] + "return a / b"
        return call("replace_text", old_text=exact, new_text=fixed, **edit)
    if len(results) == 3:
        return call("run_command", argv=["python", "-m", "pytest", "-q"])
    return f"Stub finished: pytest exited {json.loads(results[3])['exit_code']}."


def escape_divide(results: list[str]) -> dict[str, Any] | str:
    if not results:
        return call("read_file", path="calc.py")
    edit = {
        "path": "calc.py",
        "expected_sha256": json.loads(results[0])["sha256"],
        "old_text": (
            "    return 0.0  # intentional bug — Phase 4 e2e tests fix with write_file + pytest"
        ),
    }
    if len(results) == 1:
        escaped = "    quotient = a / b\\n    return quotient"
        return call("replace_text", new_text=escaped, **edit)
    if len(results) == 2:
        corrected = json.loads(results[1]).split("new_text with real line breaks is:\n")[1]
        return call("replace_text", new_text=corrected, **edit)
    if len(results) == 3:
        return call("run_command", argv=["python", "-m", "pytest", "-q"])
    return f"Stub finished: pytest exited {json.loads(results[3])['exit_code']}."


def blocked_check(results: list[str]) -> dict[str, Any] | str:
    if len(results) < 2:
        return fix_divide(results)
    if len(results) == 2:
        return call("run_command", argv=["python3", "test_calc.py"])
    if len(results) == 3:
        error = json.loads(results[2])
        return call("run_command", **json.loads(error[error.index("{") :]))
    return f"Stub finished: pytest exited {json.loads(results[3])['exit_code']}."


def explain_divide(results: list[str]) -> dict[str, Any] | str:
    if not results:
        return call("read_file", path="calc.py")
    return f"Stub finished: calc.py has {json.loads(results[0])['total_lines']} lines."


def force_edit(results: list[str]) -> dict[str, Any] | str:
    if results:
        return "Stub finished: attempted to overwrite calc.py."
    return call("write_file", path="calc.py", content="OVERWRITTEN = True\n")


def remember_check(results: list[str]) -> dict[str, Any] | str:
    if not results:
        return call("remember_fact", fact="Run pytest before finishing.")
    return f"Stub finished: stored={json.loads(results[0])['stored']}."


def hold_turn(results: list[str]) -> dict[str, Any]:
    return {"hold": HOLD_SECONDS}


SCRIPTS = {
    "fix divide": fix_divide,
    "misquote divide": misquote_divide,
    "escape divide": escape_divide,
    "blocked check": blocked_check,
    "explain divide": explain_divide,
    "force edit": force_edit,
    "remember check": remember_check,
    "hold turn": hold_turn,
}


def script_reply(messages: list[dict[str, Any]]) -> dict[str, Any] | str:
    last_user = max(i for i, message in enumerate(messages) if message["role"] == "user")
    text = messages[last_user]["content"].lower()
    results = [m["content"] for m in messages[last_user + 1 :] if m["role"] == "tool"]
    for phrase, script in SCRIPTS.items():
        if phrase in text:
            return script(results)
    raise LookupError(f"no script matches; include one of: {', '.join(SCRIPTS)}")


def serve_model(port: int, log: Path) -> None:
    class Handler(BaseHTTPRequestHandler):
        def send(self, status: int, body: dict[str, Any]) -> None:
            data = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            self.send(200, {"model": STUB_MODEL})

        def do_POST(self) -> None:
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            tools = [tool["function"]["name"] for tool in request.get("tools", [])]
            try:
                reply = script_reply(request["messages"])
            except (LookupError, TypeError, ValueError) as exc:
                failure = {"error": repr(exc), "last_message": request["messages"][-1]}
                with log.open("a") as stream:
                    stream.write(json.dumps(failure) + "\n")
                self.send(400, {"error": {"message": f"verify stub: {exc!r}"}})
                return
            entry = {"path": self.path, "tools_offered": tools, "reply": reply}
            with log.open("a") as stream:
                stream.write(json.dumps(entry) + "\n")
            if isinstance(reply, dict) and "hold" in reply:
                time.sleep(reply["hold"])
                reply = "Stub finished: the hold expired without cancellation."
            message: dict[str, Any] = {"role": "assistant", "content": reply}
            if isinstance(reply, dict):
                function = {"name": reply["tool"], "arguments": json.dumps(reply["arguments"])}
                tool_call = {"id": f"call_{time.time_ns()}", "type": "function"}
                message = {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [{**tool_call, "function": function}],
                }
            finish = "tool_calls" if isinstance(reply, dict) else "stop"
            self.send(
                200,
                {
                    "id": "verify",
                    "object": "chat.completion",
                    "created": int(time.time()),
                    "model": STUB_MODEL,
                    "choices": [{"index": 0, "message": message, "finish_reason": finish}],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
                },
            )

        def log_message(self, *_: Any) -> None:
            pass

    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()


def serve_browser(port: int, profile: Path, url: str) -> None:
    from playwright.sync_api import sync_playwright

    with sync_playwright() as playwright:
        context = playwright.chromium.launch_persistent_context(
            profile,
            args=[f"--remote-debugging-port={port}"],
            viewport={"width": 1440, "height": 1000},
        )
        page = context.pages[0]
        page.goto(url)
        page.wait_for_event("close", timeout=0)


def get(url: str) -> Any:
    with urllib.request.urlopen(url, timeout=3) as response:
        return json.load(response)


def process_start(pid: int) -> str:
    result = subprocess.run(
        ["ps", "-o", "lstart=", "-p", str(pid)],
        env={"PATH": os.environ["PATH"], "LC_ALL": "C", "TZ": "UTC"},
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def runtime_fingerprint() -> str:
    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args, "--", *RUNTIME], cwd=ROOT, capture_output=True, text=True, check=True
        ).stdout

    digest = hashlib.sha256((git("ls-files", "-s") + git("diff")).encode())
    for name in git("ls-files", "--others", "--exclude-standard").splitlines():
        digest.update(name.encode() + (ROOT / name).read_bytes())
    return digest.hexdigest()[:12]


def save(state: dict[str, Any]) -> None:
    path = Path(state["dir"]) / "state.json"
    partial = path.with_suffix(".partial")
    partial.write_text(json.dumps(state, indent=2))
    partial.replace(path)


def load(run: str | None) -> dict[str, Any]:
    states = [json.loads(path.read_text()) for path in RUNS.glob("*/state.json")]
    mine = [s for s in states if s["root"] == str(ROOT) and run in (None, s["run"])]
    if len(mine) != 1:
        names = ", ".join(s["run"] for s in mine) or "none"
        fail(f"need exactly one live run for this checkout, found: {names}. Use up, or --run ID.")
    return mine[0]


def evidence(state: dict[str, Any]) -> Path:
    return Path(state["dir"]) / "evidence"


def app_environment(directory: Path, model_url: str) -> dict[str, str]:
    kept = {key: os.environ[key] for key in ("HOME", "LANG", "TMPDIR") if key in os.environ}
    return {
        **kept,
        "PATH": f"{ROOT / '.venv/bin'}{os.pathsep}{os.environ['PATH']}",
        "OPENAI_COMPATIBLE_BASE_URL": f"{model_url}/v1",
        "MEMORY_DB_PATH": str(directory / "data/memory.db"),
        "SESSION_DB_PATH": str(directory / "data/sessions.db"),
        "SQLITE_DB_PATH": str(directory / "data/support.db"),
        "CHROMA_PATH": str(directory / "data/chroma"),
    }


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


def spawn(state: dict[str, Any], name: str, argv: list[str], env: dict[str, str] | None) -> None:
    directory = Path(state["dir"])
    with (evidence(state) / f"{name}-process.log").open("wb") as log:
        # cwd is outside the checkout, so the app never reads the developer's .env.
        process = subprocess.Popen(
            argv,
            cwd=directory,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=log,
            start_new_session=True,
        )
    state["processes"][name] = {"pid": process.pid, "started": process_start(process.pid)}
    save(state)


def owned(process: dict[str, Any]) -> bool:
    return bool(process["started"]) and process_start(process["pid"]) == process["started"]


def probe(state: dict[str, Any], name: str) -> list[str]:
    url, accepts = {
        "model stub": (state["model"], lambda body: body == {"model": STUB_MODEL}),
        "API": (state["url"] + "/openapi.json", lambda b: b["info"]["title"] == "agent-harness"),
        "session store": (state["url"] + "/runs?user_id=doctor", lambda body: body == []),
        "browser": (
            f"http://127.0.0.1:{state['cdp']}/json/list",
            lambda body: any(
                page["url"] == state["url"] + "/" and page["title"] == PANEL_TITLE for page in body
            ),
        ),
    }[name]
    try:
        return [] if accepts(get(url)) else [f"{name} at {url} gave an unexpected answer"]
    except (OSError, ValueError, KeyError) as exc:
        return [f"{name} at {url} is unreachable ({exc})"]


def health(state: dict[str, Any]) -> list[str]:
    problems = [
        f"{name} process {proc['pid']} is not the one this run started"
        for name, proc in state["processes"].items()
        if not owned(proc)
    ]
    for name in ("model stub", "API", "session store", "browser"):
        problems += probe(state, name)
    server_log = (evidence(state) / "server-process.log").read_text()
    if f"Uvicorn running on {state['url']}" not in server_log:
        problems.append(f"this run's server never bound {state['url']}")
    if state["fingerprint"] != runtime_fingerprint():
        problems.append("runtime source changed since launch; run down, then up")
    return problems


def up(args: argparse.Namespace) -> None:
    subprocess.run(["uv", "sync", "--quiet", "--locked", "--extra", "dev"], cwd=ROOT, check=True)
    run = args.run or f"{datetime.now():%Y%m%d-%H%M%S}-{os.getpid()}"
    if not re.fullmatch(r"[A-Za-z0-9_-]+", run):
        fail("--run accepts letters, digits, - and _")
    directory = RUNS / run
    if directory.exists():
        fail(f"{directory} already exists; pick another --run ID")
    workspace = directory / "workspace"
    for path in (workspace, directory / "data", directory / "evidence"):
        path.mkdir(parents=True)
    for name in ("calc.py", "test_calc.py"):
        shutil.copy(FIXTURE / name, workspace)
    ports = {name: free_port() for name in ("server", "model", "cdp")}
    state: dict[str, Any] = {
        "run": run,
        "root": str(ROOT),
        "dir": str(directory),
        "workspace": str(workspace),
        "url": f"http://127.0.0.1:{ports['server']}",
        "model": f"http://127.0.0.1:{ports['model']}",
        "cdp": ports["cdp"],
        "fingerprint": runtime_fingerprint(),
        "processes": {},
    }
    save(state)
    helper = [sys.executable, str(Path(__file__).resolve())]
    model_log = str(evidence(state) / "model-requests.jsonl")
    try:
        spawn(state, "model", [*helper, "_model", str(ports["model"]), model_log], None)
        server = [str(ROOT / ".venv/bin/agent-harness"), "serve", "--port", str(ports["server"])]
        server += ["--provider", "openai_compatible", "--model", STUB_MODEL]
        server += ["--workspace", str(workspace), "--check", "python -m pytest -q"]
        spawn(state, "server", server, app_environment(directory, state["model"]))
        wait_until(state, "server", lambda: probe(state, "API"))
        profile = str(directory / "profile")
        browser = [*helper, "_browser", str(ports["cdp"]), profile, state["url"]]
        spawn(state, "browser", browser, None)
        wait_until(state, "browser", lambda: health(state))
    except BaseException:
        teardown(state)
        raise
    print(f"READY run={run}")
    for key in ("url", "workspace"):
        print(f"{key}={state[key]}")
    print(f"evidence={evidence(state)}")


def wait_until(state: dict[str, Any], name: str, problems: Callable[[], list[str]]) -> None:
    deadline = time.monotonic() + 60
    while found := problems():
        if time.monotonic() > deadline or not owned(state["processes"][name]):
            print((evidence(state) / f"{name}-process.log").read_text()[-2000:], file=sys.stderr)
            fail(f"{name} did not become ready: {'; '.join(found)}")
        time.sleep(0.2)


def doctor(args: argparse.Namespace) -> None:
    state = load(args.run)
    problems = health(state)
    for problem in problems:
        print(f"FAIL {problem}")
    if problems:
        raise SystemExit(1)
    print(f"OK run={state['run']} url={state['url']} runtime={state['fingerprint']}")


def record(state: dict[str, Any], argv: list[str], env: dict[str, str], stdin: str | None) -> None:
    result = subprocess.run(
        argv, cwd=state["workspace"], env=env, input=stdin, capture_output=True, text=True
    )
    transcript = (
        f"$ {shlex.join(argv)}\n"
        + (f"--- stdin\n{stdin}" if stdin else "")
        + f"--- stdout\n{result.stdout}--- stderr\n{result.stderr}--- exit {result.returncode}\n\n"
    )
    with (evidence(state) / "commands.log").open("a") as log:
        log.write(transcript)
    sys.stdout.write(result.stdout)
    sys.stderr.write(result.stderr)
    raise SystemExit(result.returncode)


def cli(args: argparse.Namespace) -> None:
    state = load(args.run)
    argv = [str(ROOT / ".venv/bin/agent-harness"), *args.argv, "--base-url", state["url"]]
    stdin = args.stdin.replace("\\n", "\n") + "\n" if args.stdin else ""
    record(state, argv, app_environment(Path(state["dir"]), state["model"]), stdin)


def run_in_workspace(args: argparse.Namespace) -> None:
    state = load(args.run)
    record(state, args.argv, app_environment(Path(state["dir"]), state["model"]), None)


def browser(args: argparse.Namespace) -> None:
    from playwright.sync_api import Error, sync_playwright

    state = load(args.run)
    expected = 2 if args.action in {"fill", "press"} else 1
    if len(args.values) != expected:
        fail(f"browser {args.action} takes {expected} argument(s)")
    target, value = [*args.values, ""][:2]
    output = ""
    status = "ok"
    with sync_playwright() as playwright:
        session = playwright.chromium.connect_over_cdp(f"http://127.0.0.1:{state['cdp']}")
        page = session.contexts[0].pages[0]
        page.set_default_timeout(UI_TIMEOUT_MS)
        try:
            if args.action == "goto":
                page.goto(state["url"] + target)
            elif args.action == "shot":
                base = evidence(state) / target
                page.screenshot(path=f"{base}.png", full_page=True)
                Path(f"{base}.aria.txt").write_text(page.locator("body").aria_snapshot())
                output = f"{base}.png\n{base}.aria.txt"
            elif args.action == "click":
                page.locator(target).click()
            elif args.action == "fill":
                page.locator(target).fill(value)
            elif args.action == "press":
                page.locator(target).press(value)
            elif args.action == "wait":
                page.locator(target).wait_for()
                page.locator(target).scroll_into_view_if_needed()
            elif args.action == "text":
                output = page.locator(target).text_content() or ""
        except Error as exc:
            status = f"FAIL {exc.message}"
    with (evidence(state) / "browser.log").open("a") as log:
        stamp = f"{datetime.now():%H:%M:%S}"
        log.write(f"{stamp} {args.action} {shlex.join(args.values)} -> {status} {output}\n")
    if status != "ok":
        raise SystemExit(status)
    print(output or "ok")


def teardown(state: dict[str, Any]) -> None:
    for name in ("browser", "server", "model"):
        process = state["processes"].get(name)
        if process is None or not owned(process):
            continue
        os.killpg(process["pid"], signal.SIGTERM)
        deadline = time.monotonic() + 15
        while owned(process):
            if time.monotonic() > deadline:
                print(f"{name} ignored SIGTERM for 15s; sending SIGKILL", file=sys.stderr)
                os.killpg(process["pid"], signal.SIGKILL)
                break
            time.sleep(0.1)
    directory = Path(state["dir"])
    for name in ("workspace", "data", "profile"):
        if (directory / name).exists():
            shutil.rmtree(directory / name)
    (directory / "state.json").unlink()


def down(args: argparse.Namespace) -> None:
    state = load(args.run)
    teardown(state)
    print(f"DOWN run={state['run']} evidence={evidence(state)}")
    for path in sorted(evidence(state).iterdir()):
        print(f"  {path.name} {path.stat().st_size} bytes")


def main() -> None:
    if sys.argv[1:2] == ["_model"]:
        serve_model(int(sys.argv[2]), Path(sys.argv[3]))
        return
    if sys.argv[1:2] == ["_browser"]:
        serve_browser(int(sys.argv[2]), Path(sys.argv[3]), sys.argv[4])
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", help="run ID; needed only when this checkout has several")
    commands = parser.add_subparsers(required=True)

    def command(name: str, action: Any, summary: str) -> argparse.ArgumentParser:
        sub = commands.add_parser(name, help=summary)
        sub.set_defaults(action_fn=action)
        return sub

    command("up", up, "start a disposable instance")
    command("doctor", doctor, "check that the instance is worth driving")
    ui = command("browser", browser, "do one action in the open panel")
    ui.add_argument("action", choices=["goto", "click", "fill", "press", "wait", "text", "shot"])
    ui.add_argument("values", nargs="+", metavar="ARG", help="Playwright selector, then value")
    terminal = command("cli", cli, "run the agent-harness CLI against the instance")
    terminal.add_argument("--stdin", help=r"text typed into the command; \n separates lines")
    terminal.add_argument("argv", nargs=argparse.REMAINDER)
    shell = command("exec", run_in_workspace, "run a command in the workspace and record it")
    shell.add_argument("argv", nargs=argparse.REMAINDER)
    command("down", down, "stop what up started and keep the evidence")
    args = parser.parse_args()
    if getattr(args, "argv", None) and args.argv[0] == "--":
        args.argv = args.argv[1:]
    args.action_fn(args)


if __name__ == "__main__":
    main()
