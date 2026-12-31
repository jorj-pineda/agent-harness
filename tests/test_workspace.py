from __future__ import annotations

from pathlib import Path

import pytest

from workspace import Workspace, WorkspaceError

FIXTURE_REPO = Path(__file__).resolve().parent / "fixtures" / "tiny_repo"


def test_workspace_resolves_relative_paths() -> None:
    ws = Workspace(root=FIXTURE_REPO)
    assert ws.resolve("calc.py") == (FIXTURE_REPO / "calc.py").resolve()


def test_workspace_rejects_escape_via_parent_segments() -> None:
    ws = Workspace(root=FIXTURE_REPO)
    with pytest.raises(WorkspaceError, match="escapes workspace"):
        ws.resolve("../../etc/passwd", must_exist=False)


def test_workspace_rejects_absolute_path_outside_root(tmp_path: Path) -> None:
    ws = Workspace(root=FIXTURE_REPO)
    outside = tmp_path / "outside.txt"
    outside.write_text("secret", encoding="utf-8")
    with pytest.raises(WorkspaceError, match="escapes workspace"):
        ws.resolve(str(outside), must_exist=False)


def test_workspace_rejects_missing_path() -> None:
    ws = Workspace(root=FIXTURE_REPO)
    with pytest.raises(WorkspaceError, match="not found"):
        ws.resolve("missing.py")


def test_workspace_rejects_ignored_paths(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    ignored = repo / "node_modules" / "pkg"
    ignored.mkdir(parents=True)
    ws = Workspace(root=repo)
    with pytest.raises(WorkspaceError, match="ignored"):
        ws.resolve("node_modules/pkg", must_exist=True)


def test_relative_str_returns_posix_path() -> None:
    ws = Workspace(root=FIXTURE_REPO)
    assert ws.relative_str(ws.resolve("calc.py")) == "calc.py"


def test_workspace_rejects_embedded_null_before_resolution(tmp_path: Path) -> None:
    with pytest.raises(WorkspaceError, match="null character"):
        Workspace(root=tmp_path).resolve("file\x00name", must_exist=False)


@pytest.mark.parametrize(
    "path", [".GIT/config", ".Git/hooks/new", "sub/.gIt", "Node_Modules/pkg", ".VENV"]
)
def test_workspace_ignores_folders_whatever_their_letter_case(tmp_path: Path, path: str) -> None:
    # The default macOS file system opens .git for each of these spellings.
    workspace = Workspace(root=tmp_path)
    with pytest.raises(WorkspaceError, match="ignored"):
        workspace.resolve(path, must_exist=False)
    assert workspace.is_ignored(Path(path))


def test_workspace_only_ignores_whole_folder_names(tmp_path: Path) -> None:
    workspace = Workspace(root=tmp_path)
    for path in (".GITIGNORE", ".github/workflows/ci.yml", "my.git/a"):
        assert workspace.resolve(path, must_exist=False) == workspace.root / path


def test_workspace_matches_custom_ignored_names_in_any_letter_case(tmp_path: Path) -> None:
    workspace = Workspace(root=tmp_path, ignore_globs=("Build",))
    with pytest.raises(WorkspaceError, match="ignored"):
        workspace.resolve("build/out.txt", must_exist=False)
