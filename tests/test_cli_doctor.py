"""Offline first-run checks through the CLI, with isolated settings and fake HTTP."""

from __future__ import annotations

import os
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any
from unittest.mock import patch

import httpx
import pytest
from click.testing import Result
from typer.testing import CliRunner

from cli.main import app
from harness.config import Settings

HttpHandler = Callable[[httpx.Request], httpx.Response]


@pytest.fixture(autouse=True)
def isolated_settings(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    names = {name.upper() for name in Settings.model_fields}
    for key in names | {key for key in os.environ if key.upper() in names}:
        monkeypatch.setenv(key, "")
        monkeypatch.delenv(key)
    monkeypatch.chdir(tmp_path)


@pytest.fixture
def requests(monkeypatch: pytest.MonkeyPatch) -> list[httpx.Request]:
    return fake_http(monkeypatch, lambda _: tags("gemma4:latest"))


def fake_http(monkeypatch: pytest.MonkeyPatch, handler: HttpHandler) -> list[httpx.Request]:
    seen: list[httpx.Request] = []

    def record(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return handler(request)

    def get(url: str, *, timeout: float) -> httpx.Response:
        with httpx.Client(transport=httpx.MockTransport(record), timeout=timeout) as client:
            return client.get(url)

    monkeypatch.setattr(httpx, "get", get)
    return seen


def tags(*names: str) -> httpx.Response:
    return httpx.Response(200, json={"models": [{"name": name, "model": name} for name in names]})


def doctor(*args: str) -> Result:
    return CliRunner().invoke(app, ["doctor", *args])


def line(result: Result, label: str) -> str:
    (found,) = [row for row in result.output.splitlines() if f"] {label}: " in row]
    return found


def fake_python(directory: Path, *, exit_code: int) -> None:
    directory.mkdir()
    script = directory / "python"
    script.write_text(f"#!/bin/sh\nexit {exit_code}\n")
    script.chmod(0o755)


def test_ready_setup_has_no_blockers_or_warnings(
    requests: list[httpx.Request], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("PATH", str(Path(sys.executable).parent))
    result = doctor("--workspace", ".", "--check", "python -m pytest -q")
    assert result.exit_code == 0, result.output
    assert "blockers=0 warnings=0" in result.output
    assert str(tmp_path.resolve()) in line(result, "Workspace")
    assert [(r.method, str(r.url)) for r in requests] == [
        ("GET", "http://localhost:11434/api/tags")
    ]
    assert requests[0].extensions["timeout"]["read"] <= 10
    assert list(tmp_path.iterdir()) == []


def test_unset_workspace_and_check_only_warn(requests: list[httpx.Request]) -> None:
    result = doctor()
    assert result.exit_code == 0, result.output
    assert line(result, "Workspace").startswith("[warning]")
    assert line(result, "Check").startswith("[warning]")


@pytest.mark.parametrize(
    ("model", "installed", "status"),
    [
        ("gemma4", "gemma4:latest", "ok"),
        ("gemma4:12b", "gemma4:12b", "ok"),
        ("gemma4", "gemma4:12b", "blocker"),
        ("gemma4:12b", "gemma4:latest", "blocker"),
        ("registry:5000/gemma4", "registry:5000/gemma4:latest", "ok"),
    ],
)
def test_model_tags(
    monkeypatch: pytest.MonkeyPatch, model: str, installed: str, status: str
) -> None:
    fake_http(monkeypatch, lambda _: tags(installed))
    result = doctor("--model", model)
    assert result.exit_code == (status == "blocker")
    assert line(result, "Ollama").startswith(f"[{status}]")
    assert (f"ollama pull {model}" in result.output) == (status == "blocker")


def refuse(request: httpx.Request) -> httpx.Response:
    raise httpx.ConnectError("refused", request=request)


def stall(request: httpx.Request) -> httpx.Response:
    raise httpx.ReadTimeout("slow", request=request)


@pytest.mark.parametrize(
    ("handler", "expected"),
    [
        (refuse, "ollama serve"),
        (stall, "ReadTimeout"),
        (lambda _: httpx.Response(500), "HTTP 500"),
        (lambda _: httpx.Response(200, text="<html>"), "model list"),
        (lambda _: httpx.Response(200, json=[]), "model list"),
        (lambda _: httpx.Response(200, json={"models": ["gemma4"]}), "model list"),
    ],
)
def test_ollama_failures_block_without_leaking_url_credentials(
    monkeypatch: pytest.MonkeyPatch, handler: HttpHandler, expected: str
) -> None:
    monkeypatch.setenv("OLLAMA_HOST", "http://user:hunter2@ollama.test:1234/")
    requests = fake_http(monkeypatch, handler)
    result = doctor()
    assert result.exit_code == 1
    assert line(result, "Ollama").startswith("[blocker]")
    assert expected in line(result, "Ollama")
    assert "http://ollama.test:1234" in result.output
    assert "hunter2" not in result.output
    assert requests[0].url.path == "/api/tags"


@pytest.mark.parametrize("host", ["localhost:11434", "http://", "http://localhost:port"])
def test_malformed_ollama_host_blocks(
    monkeypatch: pytest.MonkeyPatch, requests: list[httpx.Request], host: str
) -> None:
    monkeypatch.setenv("OLLAMA_HOST", host)
    result = doctor()
    assert result.exit_code == 1
    assert "OLLAMA_HOST is not a valid URL" in line(result, "Ollama")
    assert requests == []


def test_hosted_provider_reports_unverified_without_network(
    monkeypatch: pytest.MonkeyPatch, requests: list[httpx.Request]
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-secret")
    result = doctor("--provider", "anthropic", "--model", "some-model")
    assert result.exit_code == 0, result.output
    assert line(result, "Provider").startswith("[warning]")
    assert "some-model" in line(result, "Provider")
    assert "not verified" in line(result, "Provider")
    assert "sk-secret" not in result.output
    assert requests == []


@pytest.mark.parametrize(
    ("provider", "fix"),
    [
        ("anthropic", "ANTHROPIC_API_KEY"),
        ("openai", "OPENAI_API_KEY"),
        ("openai_compatible", "OPENAI_COMPATIBLE_BASE_URL"),
        ("nonsense", "Use ollama"),
    ],
)
def test_unconfigured_provider_blocks(
    requests: list[httpx.Request], provider: str, fix: str
) -> None:
    result = doctor("--provider", provider)
    assert result.exit_code == 1
    assert line(result, "Provider").startswith("[blocker]")
    assert fix in line(result, "Provider")


def test_missing_or_non_directory_workspace_blocks(
    requests: list[httpx.Request], tmp_path: Path
) -> None:
    (tmp_path / "file").touch()
    for name in ("absent", "file"):
        result = doctor("--workspace", name)
        assert result.exit_code == 1
        assert line(result, "Workspace").startswith("[blocker]")
    assert not (tmp_path / "absent").exists()


@pytest.mark.skipif(
    os.name != "posix" or os.geteuid() == 0, reason="needs enforced POSIX permissions"
)
def test_read_only_workspace_blocks(requests: list[httpx.Request], tmp_path: Path) -> None:
    root = tmp_path / "readonly"
    root.mkdir(mode=0o500)
    result = doctor("--workspace", str(root))
    assert result.exit_code == 1
    assert "permission" in line(result, "Workspace")


@pytest.mark.parametrize("check", ["ruff check .", '["ruff", "check", "."]'])
def test_check_executable_lookup(
    requests: list[httpx.Request], monkeypatch: pytest.MonkeyPatch, tmp_path: Path, check: str
) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    monkeypatch.setenv("PATH", str(bin_dir))
    missing = doctor("--check", check)
    assert missing.exit_code == 1
    assert "'ruff' is not on PATH" in line(missing, "Check")

    marker = tmp_path / "ran"
    (bin_dir / "ruff").write_text(f"#!/bin/sh\n: > '{marker}'\n")
    (bin_dir / "ruff").chmod(0o755)
    found = doctor("--check", check)
    assert found.exit_code == 0, found.output
    assert line(found, "Check").startswith("[ok]")
    assert not marker.exists()


@pytest.mark.parametrize(("exit_code", "expected"), [(3, "pytest is not installed"), (7, "exited")])
def test_python_check_without_usable_pytest_blocks(
    requests: list[httpx.Request],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    exit_code: int,
    expected: str,
) -> None:
    fake_python(tmp_path / "bin", exit_code=exit_code)
    monkeypatch.setenv("PATH", str(tmp_path / "bin"))
    result = doctor("--check", "python3 -m pytest")
    assert result.exit_code == 1
    assert expected in line(result, "Check")


def test_pytest_lookup_does_not_execute_workspace_modules(
    requests: list[httpx.Request], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    for name in ("pytest", "conftest", "importlib"):
        (tmp_path / f"{name}.py").write_text("open('executed', 'w').close()\n")
    monkeypatch.setenv("PATH", str(Path(sys.executable).parent))
    result = doctor("--workspace", ".", "--check", "python -m pytest")
    assert result.exit_code == 0, result.output
    assert not (tmp_path / "executed").exists()


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("MAX_TOOL_ITERATIONS", "hunter2"),
        ("PROJECT_CHECK_ARGV", "[hunter2"),
        ("PROJECT_CHECK_ARGV", '["hunter2"]'),
        ("OPENAI_COMPATIBLE_BASE_URL", "http://user:hunter2@host"),
    ],
)
def test_malformed_settings_name_the_field_not_the_value(
    requests: list[httpx.Request], monkeypatch: pytest.MonkeyPatch, name: str, value: str
) -> None:
    monkeypatch.setenv(name, value)
    result = doctor()
    assert result.exit_code == 1
    assert name.lower() in line(result, "Configuration").lower()
    assert "hunter2" not in result.output
    assert requests == []


def test_malformed_model_profile_hides_nested_input(
    requests: list[httpx.Request], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MODEL_PROFILES", '{"small": {"api_key": "hunter2"}}')
    monkeypatch.setenv("MODEL_PROFILE", "small")
    result = doctor()
    assert result.exit_code == 1
    assert "MODEL_PROFILES" in line(result, "Configuration")
    assert "hunter2" not in result.output


@pytest.mark.parametrize("command", ["serve", "doctor"])
@pytest.mark.parametrize("check", ["[broken", "pytest 'open", "", "[]", "[1]"])
def test_malformed_check_flag_is_a_usage_error(command: str, check: str) -> None:
    with patch("uvicorn.run") as run:
        result = CliRunner().invoke(app, [command, "--check", check])
    assert result.exit_code == 2
    assert "--check must be" in result.output
    run.assert_not_called()


def test_flags_override_environment_like_serve(
    requests: list[httpx.Request], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DEFAULT_PROVIDER", "nonsense")
    monkeypatch.setenv("PROJECT_CHECK_ARGV", "[broken")
    monkeypatch.setenv("PATH", str(Path(sys.executable).parent))
    result = doctor("--provider", "ollama", "--check", "python -m pytest")
    assert result.exit_code == 0, result.output


def test_broken_installation_blocks(
    requests: list[httpx.Request], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from importlib import metadata, util

    package = tmp_path / "site" / "api"
    package.mkdir(parents=True)
    spec = util.spec_from_file_location("api", package / "__init__.py")
    real_find_spec = util.find_spec

    def find_spec(name: str) -> Any:
        return {"api": spec, "uvicorn": None}.get(name, real_find_spec("json"))

    def version(name: str) -> str:
        raise metadata.PackageNotFoundError(name)

    monkeypatch.setattr(util, "find_spec", find_spec)
    monkeypatch.setattr(metadata, "version", version)
    result = doctor()
    assert result.exit_code == 1
    assert "Missing agent-harness metadata, uvicorn" in line(result, "Package")
    assert line(result, "Panel").startswith("[blocker]")


def test_incomplete_panel_blocks(
    requests: list[httpx.Request], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from importlib import util

    package = tmp_path / "api"
    ui = package / "ui"
    ui.mkdir(parents=True)
    for name in ("index.html", "app.js", "style.css", "memory.js", "recovery.js"):
        (ui / name).touch()
    spec = util.spec_from_file_location("api", package / "__init__.py")
    find = util.find_spec
    monkeypatch.setattr(util, "find_spec", lambda name: spec if name == "api" else find(name))
    result = doctor()
    assert result.exit_code == 1
    assert line(result, "Panel").startswith("[blocker]")
    (ui / "recovery-submit.js").touch()
    assert doctor().exit_code == 0
