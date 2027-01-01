"""Real ripgrep/fallback searches enforce literal workspace exclusions."""

from __future__ import annotations

import asyncio
import shutil
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import pytest

from tools import ToolError, ToolRegistry
from tools.code import MAX_GREP_HITS, register_code_tools
from tools.process import ProcessTimeoutError, run_process
from workspace import Workspace


def registry(root: Path, ignore: tuple[str, ...]) -> ToolRegistry:
    result = ToolRegistry()
    register_code_tools(result, workspace=Workspace(root=root, ignore_globs=ignore))
    return result


def select_backend(backend: str, monkeypatch: pytest.MonkeyPatch) -> None:
    if backend == "python":
        monkeypatch.setattr("tools.code.shutil.which", lambda _name: None)
    elif not shutil.which("rg"):
        pytest.skip("ripgrep required for native search regression")


@pytest.mark.parametrize("backend", ["rg", "python"])
async def test_search_excludes_ignored_components_even_with_positive_glob(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend: str
) -> None:
    select_backend(backend, monkeypatch)
    for path in ["visible.py", "generated/hidden.py", "nested/generated/hidden.py", "blocked.py"]:
        target = tmp_path / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("needle\n")
    reg = registry(tmp_path, ("generated", "blocked.py"))
    assert await reg.invoke("grep_repo", {"pattern": "needle", "glob": "*.py"}) == [
        {"path": "visible.py", "line": 1, "text": "needle"}
    ]
    with pytest.raises(ToolError, match="ignored"):
        await reg.invoke("grep_repo", {"pattern": "needle", "path": "generated"})


@pytest.mark.parametrize("backend", ["rg", "python"])
async def test_ignore_names_are_literal_and_do_not_hide_similar_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend: str
) -> None:
    select_backend(backend, monkeypatch)
    for name in ["cache[1]", "cache1"]:
        (tmp_path / name).mkdir()
        (tmp_path / name / "module.py").write_text("needle\n")
    assert await registry(tmp_path, ("cache[1]",)).invoke("grep_repo", {"pattern": "needle"}) == [
        {"path": "cache1/module.py", "line": 1, "text": "needle"}
    ]


@pytest.mark.parametrize("backend", ["rg", "python"])
async def test_ignored_folder_in_another_letter_case_cannot_use_up_the_search_limits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend: str
) -> None:
    select_backend(backend, monkeypatch)
    (tmp_path / "Node_Modules").mkdir()
    (tmp_path / "Node_Modules" / "big.js").write_text("needle " * 400_000)
    (tmp_path / "app.js").write_text("needle\n")
    reg = registry(tmp_path, ("node_modules",))
    for glob in (None, "*.js"):
        assert await reg.invoke("grep_repo", {"pattern": "needle", "glob": glob}) == [
            {"path": "app.js", "line": 1, "text": "needle"}
        ]


async def test_fallback_does_not_read_outside_symlink_or_walk_ignored_tree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    select_backend("python", monkeypatch)
    root = tmp_path / "workspace"
    root.mkdir()
    outside = tmp_path / "outside.py"
    outside.write_text("outside needle\n")
    (root / "external.py").symlink_to(outside)
    (root / "ignored").mkdir()
    (root / "ignored" / "hidden.py").write_text("ignored needle\n")
    (root / "visible.py").write_text("needle\n")
    original_open = Path.open

    def guarded_open(path: Path, *args: object, **kwargs: object) -> object:
        assert path != outside
        assert "ignored" not in path.parts
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guarded_open)
    assert await registry(root, ("ignored",)).invoke("grep_repo", {"pattern": "needle"}) == [
        {"path": "visible.py", "line": 1, "text": "needle"}
    ]


@pytest.mark.parametrize("backend", ["rg", "python"])
@pytest.mark.parametrize("count", [0, MAX_GREP_HITS, MAX_GREP_HITS + 1])
async def test_exact_limit_returns_hits_but_overflow_is_explicit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend: str, count: int
) -> None:
    select_backend(backend, monkeypatch)
    (tmp_path / "module.py").write_text("needle\n" * count)
    reg = registry(tmp_path, ())
    if count > MAX_GREP_HITS:
        with pytest.raises(ToolError, match=r"results are incomplete.*Narrow"):
            await reg.invoke("grep_repo", {"pattern": "needle", "path": "module.py"})
    else:
        hits = await reg.invoke("grep_repo", {"pattern": "needle", "path": "module.py"})
        assert hits == [
            {"path": "module.py", "line": line, "text": "needle"} for line in range(1, count + 1)
        ]


@pytest.mark.parametrize("backend", ["rg", "python"])
async def test_limit_is_global_and_ignored_matches_do_not_consume_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend: str
) -> None:
    select_backend(backend, monkeypatch)
    (tmp_path / "ignored").mkdir()
    (tmp_path / "ignored" / "noise.py").write_text("needle\n" * (MAX_GREP_HITS + 1))
    for name in ["first.py", "second.py"]:
        (tmp_path / name).write_text("needle\n" * (MAX_GREP_HITS // 2))
    reg = registry(tmp_path, ("ignored",))
    hits = await reg.invoke("grep_repo", {"pattern": "needle"})
    assert len(hits) == MAX_GREP_HITS
    assert {hit["path"] for hit in hits} == {"first.py", "second.py"}
    (tmp_path / "third.py").write_text("needle\n")
    with pytest.raises(ToolError, match=r"results are incomplete.*Narrow"):
        await reg.invoke("grep_repo", {"pattern": "needle"})
    narrowed = await reg.invoke("grep_repo", {"pattern": "needle", "path": "third.py"})
    assert narrowed == [{"path": "third.py", "line": 1, "text": "needle"}]


@pytest.mark.parametrize("backend", ["rg", "python"])
async def test_overflow_names_the_files_with_the_most_matches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend: str
) -> None:
    select_backend(backend, monkeypatch)
    (tmp_path / "pkg").mkdir()
    counts = {
        "a.py": 1,
        "b.py": 7,
        "c.py": 30,
        "pkg/big.py": 250,
        "x.py": 7,
        "y.py": 2,
        "z.py": 100,
    }
    for name, count in counts.items():
        (tmp_path / name).write_text("needle needle\nother\n" * count)
    with pytest.raises(ToolError, match=r"results are incomplete.*Narrow") as caught:
        await registry(tmp_path, ()).invoke("grep_repo", {"pattern": "needle"})
    assert str(caught.value).endswith(
        "Most matching lines: pkg/big.py (250), z.py (100), c.py (30), b.py (7), x.py (7), "
        "and 2 more files."
    )


@pytest.mark.parametrize("backend", ["rg", "python"])
async def test_overflow_in_one_file_names_only_that_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend: str
) -> None:
    select_backend(backend, monkeypatch)
    (tmp_path / "only.py").write_text("needle\n" * 300)
    (tmp_path / "quiet.py").write_text("nothing\n")
    with pytest.raises(ToolError) as caught:
        await registry(tmp_path, ()).invoke("grep_repo", {"pattern": "needle"})
    assert str(caught.value).endswith("Most matching lines: only.py (300).")


@pytest.mark.parametrize("backend", ["rg", "python"])
async def test_overflow_ranks_files_that_each_pass_the_limit_by_their_real_counts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend: str
) -> None:
    select_backend(backend, monkeypatch)
    for index, name in enumerate(["a.py", "b.py", "c.py", "d.py", "e.py"]):
        (tmp_path / name).write_text("needle\n" * (120 + index))
    (tmp_path / "z_engine.py").write_text("needle\n" * 4_000)
    with pytest.raises(ToolError, match=r"Most matching lines: z_engine.py \(4000\), e.py \(124\)"):
        await registry(tmp_path, ()).invoke("grep_repo", {"pattern": "needle"})


async def test_output_cap_error_ranks_files_missing_from_the_kept_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    select_backend("rg", monkeypatch)
    monkeypatch.setattr("tools.code.MAX_GREP_OUTPUT_BYTES", 20_000)
    for index in range(20):
        (tmp_path / f"wide{index:02}.py").write_text(("needle " * 200 + "\n") * 10)
    (tmp_path / "z_hot.py").write_text("needle\n" * 90)
    (tmp_path / "min.js").write_text("needle " * 10_000)
    reg = registry(tmp_path, ())
    with pytest.raises(ToolError, match=r"results are incomplete.*lines: z_hot.py \(90\), wide00"):
        await reg.invoke("grep_repo", {"pattern": "needle", "glob": "*.py"})
    with pytest.raises(ToolError, match="output exceeded limit"):
        await reg.invoke("grep_repo", {"pattern": "needle", "path": "min.js"})


async def test_overflow_is_still_explicit_when_counting_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    select_backend("rg", monkeypatch)
    (tmp_path / "many.py").write_text("needle\n" * 300)

    async def no_counts(argv, **kwargs):
        if "--count" in argv:
            raise ProcessTimeoutError("injected")
        return await run_process(argv, **kwargs)

    monkeypatch.setattr("tools.code.run_process", no_counts)
    with pytest.raises(ToolError, match=r"results are incomplete.*search again\.$"):
        await registry(tmp_path, ()).invoke("grep_repo", {"pattern": "needle"})


async def test_fallback_overflow_still_names_files_when_a_later_file_is_too_big(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    select_backend("python", monkeypatch)
    monkeypatch.setattr("tools.code.MAX_GREP_FILE_BYTES", 2_000)
    (tmp_path / "a.py").write_text("needle\n" * 150)
    (tmp_path / "b.py").write_text("needle\n" * 1_000)
    with pytest.raises(ToolError, match=r"Most matching lines so far: a.py \(150\)\.$"):
        await registry(tmp_path, ()).invoke("grep_repo", {"pattern": "needle"})


async def test_fallback_search_leaves_the_event_loop_responsive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    select_backend("python", monkeypatch)
    source = tmp_path / "module.py"
    source.write_text("needle\n")
    loop_ran = threading.Event()
    loop_ran_during_search: list[bool] = []

    def slow_files(_workspace: Workspace, _target: Path) -> Iterator[Path]:
        loop_ran_during_search.append(loop_ran.wait(timeout=5))
        yield source

    monkeypatch.setattr("tools.code._iter_files", slow_files)
    search = asyncio.create_task(registry(tmp_path, ()).invoke("grep_repo", {"pattern": "needle"}))
    while not search.done():
        await asyncio.sleep(0.01)
        if not loop_ran_during_search:
            loop_ran.set()
    assert await search == [{"path": "module.py", "line": 1, "text": "needle"}]
    assert loop_ran_during_search == [True]


async def test_cancelled_fallback_search_stops_scanning_before_returning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    select_backend("python", monkeypatch)
    source = tmp_path / "module.py"
    source.write_text("nothing here\n")
    scanning = threading.Event()
    finished = threading.Event()
    deadline = time.monotonic() + 5

    def endless_files(_workspace: Workspace, _target: Path) -> Iterator[Path]:
        try:
            while time.monotonic() < deadline:
                scanning.set()
                time.sleep(0.05)
                yield source
        finally:
            finished.set()

    monkeypatch.setattr("tools.code._iter_files", endless_files)
    search = asyncio.create_task(registry(tmp_path, ()).invoke("grep_repo", {"pattern": "needle"}))
    assert await asyncio.to_thread(scanning.wait, 5)
    search.cancel()
    with pytest.raises(asyncio.CancelledError):
        await search
    assert finished.is_set()
    assert time.monotonic() < deadline


@pytest.mark.parametrize("backend", ["rg", "python"])
@pytest.mark.parametrize(
    ("glob", "expected"),
    [
        ("*.py", "lib/src/d.py src/a.py src/deep/c.py top.py"),
        ("**/*.py", "lib/src/d.py src/a.py src/deep/c.py top.py"),
        ("src/*.py", "src/a.py"),
        ("/*.py", "top.py"),
        ("src/**", "src/a.py src/b.ts src/deep/c.py"),
        ("src/**/*.py", "src/a.py src/deep/c.py"),
        ("**/src/*.py", "lib/src/d.py src/a.py"),
        ("src/*", "src/a.py src/b.ts"),
        ("*.{py,ts}", "lib/src/d.py src/a.py src/b.ts src/deep/c.py top.py"),
        ("{src/a,top}.py", "src/a.py top.py"),
        ("[!a].py", "lib/src/d.py src/deep/c.py"),
        ("[a-c].*", "src/a.py src/b.ts src/deep/c.py"),
        ("?.ts", "src/b.ts"),
        ("!*.py", "src/b.ts"),
        ("!src/**", "lib/src/d.py top.py"),
        ("!src", "top.py"),
        ("!deep/", "lib/src/d.py src/a.py src/b.ts top.py"),
        ("*.PY", ""),
        ("{src/**,lib/**}", "lib/src/d.py src/a.py src/b.ts src/deep/c.py"),
        ("{**/deep,**/lib}/**/*.py", "lib/src/d.py src/deep/c.py"),
        (
            "{**/*.py,**/*.ts,**/*.js,**/*.c,**/*.h}",
            "lib/src/d.py src/a.py src/b.ts src/deep/c.py top.py",
        ),
        ("!{**/deep/**,**/lib/**}", "src/a.py src/b.ts top.py"),
    ],
)
async def test_glob_selects_the_same_files_on_both_backends(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend: str, glob: str, expected: str
) -> None:
    select_backend(backend, monkeypatch)
    for name in ("top.py", "src/a.py", "src/b.ts", "src/deep/c.py", "lib/src/d.py"):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text("needle\n")
    hits = await registry(tmp_path, ()).invoke("grep_repo", {"pattern": "needle", "glob": glob})
    assert " ".join(sorted(hit["path"] for hit in hits)) == expected


@pytest.mark.parametrize("backend", ["rg", "python"])
@pytest.mark.parametrize("glob", ["[", "[^]", "{a,b", "[z-a]", "a\\"])
async def test_invalid_glob_is_an_error_not_an_empty_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend: str, glob: str
) -> None:
    select_backend(backend, monkeypatch)
    (tmp_path / "a.py").write_text("needle\n")
    with pytest.raises(ToolError, match="glob"):
        await registry(tmp_path, ()).invoke("grep_repo", {"pattern": "needle", "glob": glob})


async def test_fallback_limits_wildcards_that_would_make_matching_slow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    select_backend("python", monkeypatch)
    (tmp_path / "test_user_api.py").write_text("needle\n")
    search = registry(tmp_path, ())
    hits = await search.invoke("grep_repo", {"pattern": "needle", "glob": "**/*t*_*.py"})
    assert len(hits) == 1
    with pytest.raises(ToolError, match="at most 4"):
        await search.invoke("grep_repo", {"pattern": "needle", "glob": "*a*a*a*a*b"})


@pytest.mark.parametrize("backend", ["rg", "python"])
async def test_glob_does_not_hide_a_file_that_was_named_directly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend: str
) -> None:
    select_backend(backend, monkeypatch)
    (tmp_path / "a.py").write_text("needle\n")
    hits = await registry(tmp_path, ()).invoke(
        "grep_repo", {"pattern": "needle", "path": "a.py", "glob": "src/*.py"}
    )
    assert [hit["path"] for hit in hits] == ["a.py"]


@pytest.mark.parametrize("backend", ["rg", "python"])
async def test_excluding_a_name_does_not_hide_the_searched_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend: str
) -> None:
    select_backend(backend, monkeypatch)
    for name in ("test-utils/helper.py", "test-utils/tests/inner.py"):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text("needle\n")
    hits = await registry(tmp_path, ()).invoke(
        "grep_repo", {"pattern": "needle", "path": "test-utils", "glob": "!*test*"}
    )
    assert [hit["path"] for hit in hits] == ["test-utils/helper.py"]
