import os
import sys
from pathlib import Path

import pytest

from tests.test_workspace_search import registry
from tools import ToolError


def seed(root: Path, count: int) -> None:
    for number in range(count):
        (root / f"file{number}.py").write_bytes(b"")
    (root / "ignored").mkdir()
    (root / "ignored" / "hidden.py").write_bytes(b"")


@pytest.mark.parametrize("count", [0, 3, 4])
async def test_list_exact_limit_and_overflow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, count: int
) -> None:
    seed(tmp_path, count)
    monkeypatch.setattr("tools.code.MAX_LIST_ENTRIES", 3)
    reg = registry(tmp_path, ("ignored",))
    if count > 3:
        with pytest.raises(ToolError, match=r"list_dir exceeded.*incomplete"):
            await reg.invoke("list_dir", {})
    else:
        assert await reg.invoke("list_dir", {}) == [
            {"path": f"file{number}.py", "kind": "file"} for number in range(count)
        ]


@pytest.mark.parametrize("count", [0, 2, 3])
async def test_tree_root_counts_toward_exact_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, count: int
) -> None:
    seed(tmp_path, count)
    monkeypatch.setattr("tools.code.MAX_TREE_ENTRIES", 3)
    reg = registry(tmp_path, ("ignored",))
    if count + 1 > 3:
        with pytest.raises(ToolError, match=r"tree exceeded.*incomplete"):
            await reg.invoke("tree", {"depth": 1})
    else:
        assert await reg.invoke("tree", {"depth": 1}) == [
            {"path": ".", "kind": "dir", "depth": "0"},
            *[
                {"path": f"file{number}.py", "kind": "file", "depth": "1"}
                for number in range(count)
            ],
        ]


async def test_symlink_directories_are_visible_leaves_without_external_traversal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "workspace"
    outside = tmp_path / "outside"
    root.mkdir()
    outside.mkdir()
    (outside / "external.py").write_bytes(b"")
    (root / "external").symlink_to(outside, target_is_directory=True)
    (root / "loop").symlink_to(root, target_is_directory=True)
    (root / "broken").symlink_to("absent")
    original_iterdir = Path.iterdir

    def guarded_iterdir(path: Path):
        assert path == root
        return original_iterdir(path)

    monkeypatch.setattr(Path, "iterdir", guarded_iterdir)
    reg = registry(root, ())
    entries = await reg.invoke("list_dir", {})
    assert entries == [{"path": name, "kind": "symlink"} for name in ["broken", "external", "loop"]]
    rows = await reg.invoke("tree", {"depth": 6})
    assert rows == [
        {"path": ".", "kind": "dir", "depth": "0"},
        *[{**entry, "depth": "1"} for entry in entries],
    ]


async def test_tree_narrowing_recovers_after_global_overflow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in ["one", "two"]:
        (tmp_path / name).mkdir()
        (tmp_path / name / "module.py").write_text("user content")
    monkeypatch.setattr("tools.code.MAX_TREE_ENTRIES", 3)
    reg = registry(tmp_path, ())
    with pytest.raises(ToolError, match="results are incomplete"):
        await reg.invoke("tree", {"depth": 2})
    assert await reg.invoke("tree", {"path": "one", "depth": 1}) == [
        {"path": "one", "kind": "dir", "depth": "0"},
        {"path": "one/module.py", "kind": "file", "depth": "1"},
    ]
    assert (tmp_path / "one/module.py").read_text() == "user content"


def fill(root: Path, sizes: dict[str, int]) -> None:
    for folder, count in sizes.items():
        (root / folder).mkdir(parents=True)
        for number in range(count):
            (root / folder / f"f{number}.py").write_bytes(b"")


@pytest.mark.skipif(sys.platform == "win32", reason="chmod cannot lock a folder")
@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root reads any folder")
async def test_tree_marks_an_unreadable_folder_and_lists_the_rest(tmp_path: Path) -> None:
    locked = tmp_path / "db"
    locked.mkdir()
    (locked / "hidden.py").touch()
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "app.py").touch()
    reg = registry(tmp_path, ())
    locked.chmod(0)
    try:
        rows = await reg.invoke("tree", {"depth": 2})
        shallow = await reg.invoke("tree", {"depth": 1})
    finally:
        locked.chmod(0o700)
    assert [(row["path"], row["kind"]) for row in rows] == [
        (".", "dir"),
        ("db", "unreadable dir"),
        ("src", "dir"),
        ("src/app.py", "file"),
    ]
    # A folder at the depth limit is never opened, so the listing makes no claim about it.
    assert {row["kind"] for row in shallow} == {"dir"}


LISTINGS = [("list_dir", "MAX_LIST_ENTRIES", {}), ("tree", "MAX_TREE_ENTRIES", {"depth": 1})]


@pytest.mark.parametrize("tool,limit,arguments", LISTINGS)
async def test_overflow_names_the_largest_subfolders(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tool: str, limit: str, arguments: dict
) -> None:
    monkeypatch.setattr(f"tools.code.{limit}", 3)
    sizes = {"a": 1, "b": 4, "c": 4, "d": 0, "e": 2, "f": 3, "z/deep/er": 20, "ignored": 50}
    fill(tmp_path / "pkg", sizes)
    outside = tmp_path / "outside"
    fill(outside, {"x": 90})
    (tmp_path / "pkg" / "link").symlink_to(outside, target_is_directory=True)
    with pytest.raises(ToolError, match="results are incomplete") as caught:
        await registry(tmp_path, ("ignored",)).invoke(tool, {"path": "pkg", **arguments})
    assert str(caught.value).endswith(
        "Largest subfolders by total entries inside: pkg/z (22), pkg/b (4), pkg/c (4), "
        "pkg/f (3), pkg/e (2), and 2 more folders."
    )


@pytest.mark.parametrize("tool,limit,arguments", LISTINGS)
async def test_overflow_says_when_there_is_no_subfolder_to_narrow_to(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tool: str, limit: str, arguments: dict
) -> None:
    monkeypatch.setattr(f"tools.code.{limit}", 3)
    seed(tmp_path, 9)
    with pytest.raises(ToolError, match=r"incomplete.*There are no subfolders to narrow to\.$"):
        await registry(tmp_path, ("ignored",)).invoke(tool, arguments)


@pytest.mark.parametrize("tool,limit,arguments", LISTINGS)
async def test_overflow_names_no_folder_when_they_cannot_all_be_counted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tool: str, limit: str, arguments: dict
) -> None:
    monkeypatch.setattr(f"tools.code.{limit}", 3)
    fill(tmp_path, {"a": 5, "b": 5, "c": 5, "d": 5})
    reg = registry(tmp_path, ())
    monkeypatch.setattr("tools.code.MAX_COUNTED_ENTRIES", 24)
    with pytest.raises(ToolError, match=r"subfolders.*a \(5\)"):
        await reg.invoke(tool, arguments)
    monkeypatch.setattr("tools.code.MAX_COUNTED_ENTRIES", 23)
    with pytest.raises(ToolError, match="results are incomplete") as over_bound:
        await reg.invoke(tool, arguments)
    monkeypatch.setattr("tools.code.MAX_COUNTED_ENTRIES", 24)
    original_scandir = os.scandir

    def deny_c(path):
        if Path(path).name == "c":
            raise PermissionError("injected")
        return original_scandir(path)

    monkeypatch.setattr("tools.code.os.scandir", deny_c)
    with pytest.raises(ToolError, match="results are incomplete") as unreadable:
        await reg.invoke(tool, arguments)
    assert "subfolder" not in str(over_bound.value) + str(unreadable.value)
