from __future__ import annotations

import asyncio
import shlex
import shutil
import sys
from dataclasses import dataclass
from importlib import metadata, util
from os import R_OK, W_OK, X_OK, access
from pathlib import Path
from typing import TYPE_CHECKING, Literal
from urllib.parse import urlsplit

import httpx

if TYPE_CHECKING:
    from harness.config import Settings

Status = Literal["ok", "warning", "blocker"]

MIN_PYTHON = (3, 11)
OLLAMA_TIMEOUT_SECONDS = 5.0
PYTEST_PROBE_TIMEOUT_SECONDS = 10.0
PYTEST_MISSING_EXIT = 3
PYTEST_PROBE = (
    "import sys; sys.path = [p for p in sys.path if p]; import importlib.util; "
    f"sys.exit(0 if importlib.util.find_spec('pytest') else {PYTEST_MISSING_EXIT})"
)
REINSTALL = "Reinstall agent-harness (`uv sync` in a checkout, or reinstall the wheel)."


@dataclass(frozen=True)
class Finding:
    status: Status
    label: str
    message: str


def run_doctor() -> list[Finding]:
    findings = _check_installation()
    try:
        from harness.config import Settings
    except ImportError as exc:
        missing = exc.name or "unknown module"
        return [*findings, Finding("blocker", "Package", f"Cannot import {missing}. {REINSTALL}")]
    try:
        settings = Settings()
    except (ValueError, OSError) as exc:
        message = (
            f"{_settings_error(exc)}. Fix the environment, .env, or flags; "
            "provider, workspace, and check were not inspected."
        )
        return [*findings, Finding("blocker", "Configuration", message)]
    findings.append(_check_provider(settings))
    workspace, workspace_finding = _check_workspace(settings.default_workspace_root)
    findings.append(workspace_finding)
    findings.append(_check_verification(settings.project_check_argv, workspace))
    return findings


def _check_installation() -> list[Finding]:
    version = ".".join(map(str, sys.version_info[:3]))
    findings = [
        Finding("ok", "Python", version)
        if sys.version_info[:2] >= MIN_PYTHON
        else Finding("blocker", "Python", f"{version} is too old. Install Python 3.11 or newer.")
    ]

    missing = [name for name in ("api", "fastapi", "uvicorn") if util.find_spec(name) is None]
    try:
        installed = metadata.version("agent-harness")
    except metadata.PackageNotFoundError:
        missing.insert(0, "agent-harness metadata")
    findings.append(
        Finding("blocker", "Package", f"Missing {', '.join(missing)}. {REINSTALL}")
        if missing
        else Finding("ok", "Package", f"agent-harness {installed}")
    )

    api_spec = util.find_spec("api")
    if api_spec is not None and api_spec.origin is not None:
        from api import panel_directory

        ui = panel_directory(Path(api_spec.origin).resolve().parent)
        findings.append(
            Finding("ok", "Panel", "browser panel files found")
            if all(
                (ui / name).is_file()
                for name in (
                    "index.html",
                    "app.js",
                    "style.css",
                    "memory.js",
                    "recovery.js",
                    "recovery-submit.js",
                )
            )
            else Finding("blocker", "Panel", f"Browser panel files are missing. {REINSTALL}")
        )
    return findings


def _settings_error(exc: ValueError | OSError) -> str:
    from pydantic import ValidationError
    from pydantic_settings import SettingsError

    from harness.config import Settings

    if isinstance(exc, ValidationError):
        messages = []
        for error in exc.errors(include_input=False, include_url=False, include_context=False):
            location = error["loc"]
            if location and location[0] not in Settings.model_fields:
                return "Check MODEL_PROFILE and MODEL_PROFILES for invalid names or missing fields"
            field = str(location[0]).upper() if location else "Settings"
            messages.append(f"{field}: {error['msg'].splitlines()[0].rstrip('.')}")
        return "; ".join(dict.fromkeys(messages))
    if isinstance(exc, SettingsError):
        return str(exc)
    return f"Settings could not be read ({type(exc).__name__})"


def _check_provider(settings: Settings) -> Finding:
    from harness.providers import configured_model, configured_provider_names

    provider = settings.default_provider
    if provider not in configured_provider_names(settings):
        fixes = {
            "anthropic": "Set ANTHROPIC_API_KEY.",
            "openai": "Set OPENAI_API_KEY.",
            "openai_compatible": "Set OPENAI_COMPATIBLE_BASE_URL and OPENAI_COMPATIBLE_MODEL.",
        }
        fix = fixes.get(provider, "Use ollama, anthropic, openai, or openai_compatible.")
        return Finding("blocker", "Provider", f"{provider!r} is not configured. {fix}")
    model = configured_model(provider, settings)
    if provider == "ollama":
        return _check_ollama(settings.ollama_host, model)
    return Finding(
        "warning",
        "Provider",
        f"{provider} is configured with model {model!r}. Credentials, endpoint, and model "
        "were not verified; doctor sends no requests to this provider.",
    )


def _check_ollama(host: str, model: str) -> Finding:
    def blocker(message: str) -> Finding:
        return Finding("blocker", "Ollama", message)

    try:
        parsed = urlsplit(host)
        valid = parsed.scheme in {"http", "https"} and bool(parsed.hostname)
        public_host = repr(
            f"{parsed.scheme}://{parsed.hostname}" + (f":{parsed.port}" if parsed.port else "")
        )
    except ValueError:
        valid = False
    if not valid:
        return blocker("OLLAMA_HOST is not a valid URL. Use a form like http://localhost:11434.")

    try:
        response = httpx.get(f"{host.rstrip('/')}/api/tags", timeout=OLLAMA_TIMEOUT_SECONDS)
        response.raise_for_status()
        names = {
            entry[key]
            for entry in response.json()["models"]
            for key in ("name", "model")
            if isinstance(entry.get(key), str)
        }
    except httpx.HTTPStatusError as exc:
        return blocker(
            f"{public_host} returned HTTP {exc.response.status_code}. Check OLLAMA_HOST."
        )
    except (httpx.HTTPError, httpx.InvalidURL) as exc:
        return blocker(
            f"Cannot reach {public_host} ({type(exc).__name__}). Start Ollama with `ollama serve`, "
            "or correct OLLAMA_HOST."
        )
    except (ValueError, KeyError, TypeError, AttributeError):
        return blocker(f"{public_host} did not return an Ollama model list. Check OLLAMA_HOST.")

    # Ollama treats an untagged name as :latest. A colon before the last slash is a port.
    tagged = model if ":" in model.rsplit("/", 1)[-1] else f"{model}:latest"
    if tagged not in names:
        return blocker(
            f"Model {model!r} is not installed at {public_host}. "
            f"Run `ollama pull {shlex.quote(model)}`, or choose one from `ollama list` "
            "with --model."
        )
    return Finding("ok", "Ollama", f"{public_host} has model {model!r} (inference not tested)")


def _check_workspace(configured: Path | None) -> tuple[Path | None, Finding]:
    if configured is None:
        return None, Finding(
            "warning",
            "Workspace",
            "Skipped; none set. Pass --workspace DIR, or enter a path when creating a session.",
        )
    try:
        root = configured.expanduser().resolve()
        is_dir = root.is_dir()
    except (OSError, RuntimeError, ValueError):
        root, is_dir = configured, False
    shown = repr(str(root))
    if not is_dir:
        return None, Finding(
            "blocker",
            "Workspace",
            f"{shown} is not an accessible directory. Create it or correct --workspace.",
        )
    if not access(root, R_OK | W_OK | X_OK):
        return None, Finding(
            "blocker",
            "Workspace",
            f"{shown} needs read, write, and search permission. Fix it or use another directory.",
        )
    return root, Finding("ok", "Workspace", f"{shown} permissions allow reads and writes")


def _check_verification(argv: list[str] | None, workspace: Path | None) -> Finding:
    if argv is None:
        return Finding(
            "warning",
            "Check",
            "Skipped; none set. Pass --check 'python -m pytest -q' to require a passing check.",
        )
    from tools.process import (
        ProcessTimeoutError,
        command_environment,
        command_executable,
        run_process,
    )

    command = command_executable(argv[0])
    env = command_environment()
    executable = shutil.which(command, path=env.get("PATH"))
    if executable is None:
        return Finding(
            "blocker",
            "Check",
            f"{command!r} is not on PATH. Install it or activate its environment.",
        )
    if not Path(executable).is_absolute():
        return Finding("blocker", "Check", f"Use an absolute PATH entry for {command!r}.")
    if command != "python":
        return Finding("ok", "Check", f"{command!r} found on PATH (check not run)")

    # Version managers can select a different interpreter for each directory.
    try:
        probe = asyncio.run(
            run_process(
                [executable, "-c", PYTEST_PROBE],
                cwd=workspace or Path.cwd(),
                timeout_seconds=PYTEST_PROBE_TIMEOUT_SECONDS,
                output_limit=0,
            )
        )
    except (OSError, ProcessTimeoutError) as exc:
        return Finding(
            "blocker",
            "Check",
            f"{executable!r} could not be started ({type(exc).__name__}). Repair that Python.",
        )
    if probe.exit_code == 0:
        return Finding("ok", "Check", f"pytest is available to {executable!r} (check not run)")
    if probe.exit_code == PYTEST_MISSING_EXIT:
        return Finding(
            "blocker",
            "Check",
            f"pytest is not installed for {executable!r}. Install it there, or activate the "
            "environment that has it.",
        )
    return Finding(
        "blocker",
        "Check",
        f"{executable!r} exited {probe.exit_code} during the pytest lookup. Repair that Python.",
    )
