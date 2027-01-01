from __future__ import annotations

import asyncio
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from tools import ToolError, ToolRegistry
from tools.code import build_code_tools, register_code_tools
from tools.process import ProcessResult, ProcessTimeoutError
from workspace import Workspace

FIXTURE_REPO = Path(__file__).resolve().parent / "fixtures" / "tiny_repo"


@pytest.fixture
def workspace() -> Workspace:
    return Workspace(root=FIXTURE_REPO)


@pytest.fixture
def registry(workspace: Workspace) -> ToolRegistry:
    reg = ToolRegistry()
    register_code_tools(reg, workspace=workspace)
    return reg


async def test_read_file_returns_line_range(registry: ToolRegistry) -> None:
    result = await registry.invoke(
        "read_file", {"path": "calc.py", "start_line": 1, "end_line": 10}
    )
    assert result["path"] == "calc.py"
    assert result["start_line"] == 1
    assert "def add" in result["content"]


async def test_read_file_rejects_escape(registry: ToolRegistry) -> None:
    with pytest.raises(ToolError, match="escapes workspace"):
        await registry.invoke("read_file", {"path": "../../../etc/passwd"})


async def test_grep_repo_finds_pattern(registry: ToolRegistry) -> None:
    hits = await registry.invoke("grep_repo", {"pattern": "def add", "path": ".", "glob": "*.py"})
    assert any(h["path"] == "calc.py" and h["line"] >= 1 for h in hits)


async def test_grep_repo_handles_single_file_option_pattern_and_colon_path(tmp_path: Path) -> None:
    if not shutil.which("rg"):
        pytest.skip("ripgrep is required for this regression")
    target = tmp_path / "module:one.py"
    target.write_text("first\n-needle: found\n", encoding="utf-8")
    reg = ToolRegistry()
    register_code_tools(reg, workspace=Workspace(root=tmp_path))
    hits = await reg.invoke("grep_repo", {"pattern": "-needle", "path": "module:one.py"})
    assert hits == [{"path": "module:one.py", "line": 2, "text": "-needle: found"}]


async def test_grep_repo_keeps_newlines_in_ripgrep_filenames(tmp_path: Path) -> None:
    if not shutil.which("rg"):
        pytest.skip("ripgrep is required for this regression")
    name = "line\nbreak.py"
    (tmp_path / name).write_bytes(b"needle first\r\nmiss\nneedle last")
    (tmp_path / "other.py").write_text("needle also\n")
    reg = ToolRegistry()
    register_code_tools(reg, workspace=Workspace(root=tmp_path))
    hits = await reg.invoke("grep_repo", {"pattern": "needle"})
    assert sorted((hit["path"], hit["line"], hit["text"]) for hit in hits) == [
        (name, 1, "needle first"),
        (name, 3, "needle last"),
        ("other.py", 1, "needle also"),
    ]


async def test_read_file_large_file_in_bounded_slices_and_hash(tmp_path: Path) -> None:
    target = tmp_path / "large.py"
    target.write_bytes(b"line\n" * 60_000)
    reg = ToolRegistry()
    register_code_tools(reg, workspace=Workspace(root=tmp_path))
    result = await reg.invoke(
        "read_file", {"path": "large.py", "start_line": 59_999, "end_line": 60_000}
    )
    assert result == {
        "path": "large.py",
        "start_line": 59_999,
        "end_line": 60_000,
        "content": "line\nline",
        "total_lines": 60_000,
        "sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
    }
    with pytest.raises(ToolError, match="Line range exceeds"):
        await reg.invoke("read_file", {"path": "large.py"})


@pytest.mark.parametrize(
    "request_range,first,last",
    [
        ({}, 1, 500),
        ({"start_line": 600}, 600, 1099),
        ({"start_line": 1, "end_line": 1189}, 1, 500),
    ],
)
async def test_read_file_line_limit_names_the_length_and_a_range_that_works(
    tmp_path: Path, request_range, first, last
) -> None:
    (tmp_path / "big.py").write_text("x = 1\n" * 1189)
    reg = ToolRegistry()
    register_code_tools(reg, workspace=Workspace(root=tmp_path))
    with pytest.raises(ToolError, match="Line range exceeds 500 lines") as caught:
        await reg.invoke("read_file", {"path": "big.py", **request_range})
    assert "big.py has 1189 lines" in str(caught.value)
    assert f"start_line={first} and end_line={last}" in str(caught.value)
    part = await reg.invoke("read_file", {"path": "big.py", "start_line": first, "end_line": last})
    assert (part["start_line"], part["end_line"]) == (first, last)


async def test_read_file_byte_limit_names_a_range_that_works(tmp_path: Path) -> None:
    (tmp_path / "wide.txt").write_text(("y" * 9_999 + "\n") * 100)
    reg = ToolRegistry()
    register_code_tools(reg, workspace=Workspace(root=tmp_path))
    with pytest.raises(ToolError, match="Selected range exceeds 256000 bytes") as caught:
        await reg.invoke("read_file", {"path": "wide.txt", "start_line": 3})
    assert "wide.txt has 100 lines" in str(caught.value)
    assert "start_line=3 and end_line=27" in str(caught.value)
    part = await reg.invoke("read_file", {"path": "wide.txt", "start_line": 3, "end_line": 27})
    assert part["end_line"] == 27


async def test_read_file_says_when_one_line_is_too_long_to_return(tmp_path: Path) -> None:
    (tmp_path / "data.json").write_text("short\n" + "z" * 300_000)
    reg = ToolRegistry()
    register_code_tools(reg, workspace=Workspace(root=tmp_path))
    with pytest.raises(ToolError, match="Selected range exceeds") as caught:
        await reg.invoke("read_file", {"path": "data.json", "start_line": 2})
    assert "Line 2 of 2 is too long" in str(caught.value)
    assert "end_line=" not in str(caught.value)


async def test_read_file_range_past_the_end_of_a_short_file_returns_the_file(
    tmp_path: Path,
) -> None:
    (tmp_path / "short.py").write_text("x = 1\n" * 300)
    reg = ToolRegistry()
    register_code_tools(reg, workspace=Workspace(root=tmp_path))
    result = await reg.invoke("read_file", {"path": "short.py", "start_line": 1, "end_line": 1000})
    assert (result["end_line"], result["total_lines"]) == (300, 300)


async def test_grep_fallback_line_numbers_match_read_file(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr("tools.code.shutil.which", lambda _name: None)
    (tmp_path / "source.txt").write_bytes("first\r\nleft\rright\u2028needle\nplain\n".encode())
    reg = ToolRegistry()
    register_code_tools(reg, workspace=Workspace(root=tmp_path))
    hits = await reg.invoke("grep_repo", {"pattern": "needle"})
    assert hits == [{"path": "source.txt", "line": 2, "text": "left\rright\u2028needle"}]
    selected = await reg.invoke("read_file", {"path": "source.txt", "start_line": 2, "end_line": 2})
    assert selected["content"] == hits[0]["text"]


async def test_read_file_empty_and_oversized_selected_line(tmp_path: Path) -> None:
    (tmp_path / "empty.py").write_bytes(b"")
    (tmp_path / "long.py").write_bytes(b"a" * 256_001)
    reg = ToolRegistry()
    register_code_tools(reg, workspace=Workspace(root=tmp_path))
    empty = await reg.invoke("read_file", {"path": "empty.py"})
    assert (empty["content"], empty["total_lines"], empty["end_line"]) == ("", 0, 0)
    with pytest.raises(ToolError, match="Selected range exceeds"):
        await reg.invoke("read_file", {"path": "long.py", "start_line": 1, "end_line": 1})


async def test_grep_fallback_skips_discovered_file_symlink_aliases(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setattr("tools.code.shutil.which", lambda _name: None)
    (tmp_path / "source.txt").write_text("needle\n")
    (tmp_path / "alias.txt").symlink_to("source.txt")
    reg = ToolRegistry()
    register_code_tools(reg, workspace=Workspace(root=tmp_path))
    hits = await reg.invoke("grep_repo", {"pattern": "needle"})
    assert hits == [{"path": "source.txt", "line": 1, "text": "needle"}]


async def test_replace_text_returns_diff_and_refuses_stale_or_ambiguous_edits(
    tmp_path: Path,
) -> None:
    target = tmp_path / "calc.py"
    target.write_text("a = 1\nb = 1\n", encoding="utf-8")
    reg = ToolRegistry()
    register_code_tools(reg, workspace=Workspace(root=tmp_path))
    read = await reg.invoke("read_file", {"path": "calc.py"})
    with pytest.raises(ToolError, match="found 2"):
        await reg.invoke(
            "replace_text",
            {
                "path": "calc.py",
                "old_text": "= 1",
                "new_text": "= 2",
                "expected_sha256": read["sha256"],
            },
        )
    assert target.read_text(encoding="utf-8") == "a = 1\nb = 1\n"
    result = await reg.invoke(
        "replace_text",
        {
            "path": "calc.py",
            "old_text": "a = 1",
            "new_text": "a = 2",
            "expected_sha256": read["sha256"],
        },
    )
    assert target.read_text(encoding="utf-8") == "a = 2\nb = 1\n"
    assert "-a = 1" in result["diff"] and "+a = 2" in result["diff"]
    assert result["sha256"] == hashlib.sha256(target.read_bytes()).hexdigest()
    with pytest.raises(ToolError, match="File changed since read_file"):
        await reg.invoke(
            "replace_text",
            {
                "path": "calc.py",
                "old_text": "b = 1",
                "new_text": "b = 2",
                "expected_sha256": read["sha256"],
            },
        )


async def test_replace_diff_keeps_lf_coordinates_and_marks_unterminated_lines(tmp_path):
    raw = "prefix\rold\u2028suffix".encode()
    target = tmp_path / "a.py"
    target.write_bytes(raw)
    reg = ToolRegistry()
    register_code_tools(reg, workspace=Workspace(root=tmp_path))
    result = await reg.invoke(
        "replace_text",
        {
            "path": "a.py",
            "old_text": "old",
            "new_text": "new",
            "expected_sha256": hashlib.sha256(raw).hexdigest(),
        },
    )
    assert result["diff"] == (
        "--- a/a.py\n+++ b/a.py\n@@ -1 +1 @@\n"
        "-prefix\rold\u2028suffix\n\\ No newline at end of file\n"
        "+prefix\rnew\u2028suffix\n\\ No newline at end of file\n"
    )
    assert target.read_bytes() == "prefix\rnew\u2028suffix".encode()


async def test_replace_text_mismatch_errors_say_how_to_fix_the_call(tmp_path: Path) -> None:
    target = tmp_path / "dedupe.py"
    source = "def dedupe(items):\n    return list(set(items))\n"
    target.write_text(source, encoding="utf-8")
    reg = ToolRegistry()
    register_code_tools(reg, workspace=Workspace(root=tmp_path))
    sha = (await reg.invoke("read_file", {"path": "dedupe.py"}))["sha256"]

    async def replace(old_text: str) -> None:
        await reg.invoke(
            "replace_text",
            {"path": "dedupe.py", "old_text": old_text, "new_text": "x", "expected_sha256": sha},
        )

    with pytest.raises(ToolError, match="backslash and n where the file has line breaks"):
        await replace("def dedupe(items):\\n    return list(set(items))")
    with pytest.raises(ToolError, match="Copy old_text exactly"):
        await replace("def dedupe(values):")
    with pytest.raises(ToolError, match="Copy old_text exactly"):
        await replace("missing\\nlines")
    with pytest.raises(ToolError, match="Include more surrounding lines"):
        await replace("e")
    assert target.read_text(encoding="utf-8") == source


async def _replace_in_new_file(target: Path, source: str, old_text: str, new_text: str) -> None:
    await asyncio.to_thread(target.write_bytes, source.encode())
    reg = ToolRegistry()
    register_code_tools(reg, workspace=Workspace(root=target.parent))
    sha = (await reg.invoke("read_file", {"path": target.name}))["sha256"]
    await reg.invoke(
        "replace_text",
        {
            "path": target.name,
            "old_text": old_text,
            "new_text": new_text,
            "expected_sha256": sha,
        },
    )


async def test_replace_text_shows_the_file_text_when_old_text_has_literal_newlines(
    tmp_path: Path,
) -> None:
    source = "def dedupe(items):\n    return list(set(items))\n"
    with pytest.raises(ToolError, match="backslash and n where the file has line breaks") as error:
        await _replace_in_new_file(
            tmp_path / "dedupe.py", source, source.rstrip().replace("\n", "\\n"), "x"
        )
    assert str(error.value).endswith(f"The exact file text is:\n{source.rstrip()}")


@pytest.mark.parametrize("line_break", ["\n", "\r\n", "\r", "\n\f\n"])
async def test_replace_text_rejects_literal_newlines_in_python_code(
    tmp_path: Path, line_break: str
) -> None:
    target = tmp_path / "dedupe.py"
    source = f'"""é"""{line_break}def dedupe(items):{line_break}    return list(set(items))'
    intended = "    seen = dict.fromkeys(items)\n    return list(seen)"
    with pytest.raises(ToolError, match="new_text contains the two characters backslash") as error:
        await _replace_in_new_file(
            target, source, "    return list(set(items))", intended.replace("\n", "\\n")
        )
    assert "No edit was applied" in str(error.value)
    assert str(error.value).endswith(f"new_text with real line breaks is:\n{intended}")
    assert target.read_bytes() == source.encode()

    await _replace_in_new_file(target, source, "    return list(set(items))", intended)
    assert target.read_bytes().decode().endswith(intended)


async def test_replace_text_rejects_a_literal_newline_after_a_multiline_docstring(
    tmp_path: Path,
) -> None:
    with pytest.raises(ToolError, match="new_text contains the two characters"):
        await _replace_in_new_file(
            tmp_path / "a.py",
            "def f():\n    return 1\n",
            "    return 1",
            '    """One\n    two.\n    """\\n    return 2',
        )


@pytest.mark.parametrize(
    "new_text",
    [
        'x = "a\\n"\\ny = 2',
        "x = 2\\ny = 3\n# Example input: first\\nsecond",
        'x = 2\\ny = r"""a\\nb"""',
    ],
)
async def test_replace_text_suggests_nothing_when_a_literal_newline_may_be_intended(
    tmp_path: Path, new_text: str
) -> None:
    with pytest.raises(ToolError, match="new_text contains the two characters") as error:
        await _replace_in_new_file(tmp_path / "a.py", "x = 1\n", "x = 1", new_text)
    assert "new_text with real line breaks is" not in str(error.value)


@pytest.mark.parametrize(
    ("source", "old_text", "new_text"),
    [
        ("# Example: old\nx = 1\n", "old\nx = 1", "first\\nprint(42)\nx = 2\\ny = 3"),
        ('s = """old"""\n', 'old"""', 'a\\nb"""\\nx = 1'),
        ('s = rf"""old{(1)}"""\n', "old{(1)}", "first\\nsecond{(1\\n+2)}"),
    ],
)
async def test_replace_text_suggestion_respects_the_text_around_the_edit(
    tmp_path: Path, source: str, old_text: str, new_text: str
) -> None:
    target = tmp_path / "a.py"
    try:
        await _replace_in_new_file(target, source, old_text, new_text)
    except ToolError as error:
        assert "new_text with real line breaks is" not in str(error)


@pytest.mark.parametrize("new_text", ["def f():\\n\\treturn 1", "x = 1\\r\\ny = 2"])
async def test_replace_text_rejects_literal_newlines_beside_other_escapes(
    tmp_path: Path, new_text: str
) -> None:
    with pytest.raises(ToolError, match="new_text contains the two characters"):
        await _replace_in_new_file(tmp_path / "a.py", "pass\n", "pass", new_text)


async def test_replace_text_suggests_a_correction_around_plain_strings(tmp_path: Path) -> None:
    with pytest.raises(ToolError) as error:
        await _replace_in_new_file(tmp_path / "a.py", "x = 1\n", "x = 1", "x = \"a b\"\\ny = 'b'")
    assert str(error.value).endswith("new_text with real line breaks is:\nx = \"a b\"\ny = 'b'")


async def test_replace_text_rejects_literal_newlines_in_a_file_with_a_byte_order_mark(
    tmp_path: Path,
) -> None:
    with pytest.raises(ToolError, match="new_text contains the two characters"):
        await _replace_in_new_file(tmp_path / "a.py", "\ufeffx = 1\n", "x = 1", "x = 2\\ny = 3")


@pytest.mark.parametrize(
    ("name", "source", "old_text", "new_text"),
    [
        ("a.py", "x = 1\n", "x = 1", 'x = "a\\nb"'),
        ("a.py", "x = 1\n", "x = 1", "x = r'\\n'  # split on \\n"),
        ("a.py", '"""Split\nlines."""\n', "lines.", "on \\n only."),
        ("a.py", "x = 1\n", "x = 1", 'x = f"{1}\\n"\nprint(x)'),
        ("a.py", "def broken(:\nx = 1\n", "x = 1", 'x = "\\n"'),
        ("a.py", "y = 1\\nz = 2\nx = 1\n", "x = 1", 'x = "\\n"'),
        ("a.py", "x = 1\\ny = 2\n", "x = 1", 'x = "\\n"'),
        ("a.js", "const x = 1;\n", "1", "/\\n/"),
        ("a.md", "Text\n", "Text", "Use \\n here"),
    ],
)
async def test_replace_text_keeps_legitimate_literal_newlines(
    tmp_path: Path, name: str, source: str, old_text: str, new_text: str
) -> None:
    target = tmp_path / name
    await _replace_in_new_file(target, source, old_text, new_text)
    assert target.read_text(encoding="utf-8") == source.replace(old_text, new_text)


async def test_replace_schema_examples_survive_wire_json_and_execute_exactly(
    tmp_path: Path,
) -> None:
    reg = ToolRegistry()
    register_code_tools(reg, workspace=Workspace(root=tmp_path))
    spec = next(s for s in reg.as_tool_specs() if s.name == "replace_text")
    properties = json.loads(spec.model_dump_json())["parameters_schema"]["properties"]
    old = properties["old_text"]["examples"][0]
    new = properties["new_text"]["examples"][0]
    target = tmp_path / "example.py"
    target.write_bytes(b"value = 1\nprint(value)\n")
    read = await reg.invoke("read_file", {"path": "example.py"})
    arguments = json.loads(
        json.dumps(
            {
                "path": "example.py",
                "old_text": old,
                "new_text": new,
                "expected_sha256": read["sha256"],
            }
        )
    )
    await reg.invoke("replace_text", arguments)
    assert target.read_bytes() == b"value = 2\nprint(value)\n"


@pytest.mark.parametrize(
    "bad_hash",
    ["a" * 63, "a" * 65, "A" * 64, "g" * 64, "a" * 64 + "\n", " " + "a" * 64, ""],
)
async def test_replace_text_invalid_hash_explains_recovery_before_file_access(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad_hash: str
) -> None:
    target = tmp_path / "calc.py"
    target.write_bytes(b"user = 1\n")
    target.chmod(0o640)
    reg = ToolRegistry()
    register_code_tools(reg, workspace=Workspace(root=tmp_path))

    def unexpected_access(*args, **kwargs):
        pytest.fail("Malformed hashes must reject before workspace resolution")

    monkeypatch.setattr(Workspace, "resolve", unexpected_access)
    with pytest.raises(ToolError, match="exactly 64 lowercase hexadecimal") as failure:
        await reg.invoke(
            "replace_text",
            {"path": "calc.py", "old_text": "1", "new_text": "2", "expected_sha256": bad_hash},
        )
    assert "Copy the complete sha256 from the latest read_file result" in str(failure.value)
    assert "arguments were not rewritten" in str(failure.value)
    assert target.read_bytes() == b"user = 1\n"
    assert target.stat().st_mode & 0o777 == 0o640


async def test_replace_text_corrected_hash_still_requires_current_file(tmp_path: Path) -> None:
    target = tmp_path / "calc.py"
    target.write_bytes(b"user = 1\n")
    reg = ToolRegistry()
    register_code_tools(reg, workspace=Workspace(root=tmp_path))
    read = await reg.invoke("read_file", {"path": "calc.py"})
    args = {"path": "calc.py", "old_text": "1", "new_text": "2", "expected_sha256": read["sha256"]}
    with pytest.raises(ToolError, match="Copy the complete sha256"):
        await reg.invoke("replace_text", {**args, "expected_sha256": read["sha256"][:-1]})
    target.write_bytes(b"user = 1\nlater_user = True\n")
    with pytest.raises(ToolError, match="File changed since read_file"):
        await reg.invoke("replace_text", args)
    assert target.read_bytes() == b"user = 1\nlater_user = True\n"


async def test_replace_text_preserves_literal_escapes_and_does_not_misdiagnose_tabs(
    tmp_path: Path,
) -> None:
    target = tmp_path / "escapes.py"
    target.write_text('value = "\\n"\n\tpass\n', encoding="utf-8")
    reg = ToolRegistry()
    register_code_tools(reg, workspace=Workspace(root=tmp_path))
    sha = (await reg.invoke("read_file", {"path": "escapes.py"}))["sha256"]
    with pytest.raises(ToolError, match="Copy old_text exactly"):
        await reg.invoke(
            "replace_text",
            {"path": "escapes.py", "old_text": "\\tpass", "new_text": "x", "expected_sha256": sha},
        )
    await reg.invoke(
        "replace_text",
        {"path": "escapes.py", "old_text": '"\\n"', "new_text": '"x"', "expected_sha256": sha},
    )
    assert target.read_text(encoding="utf-8") == 'value = "x"\n\tpass\n'


async def test_replace_text_rejects_escape_non_utf8_and_noop(tmp_path: Path) -> None:
    target = tmp_path / "binary.py"
    target.write_bytes(b"\xff")
    reg = ToolRegistry()
    register_code_tools(reg, workspace=Workspace(root=tmp_path))
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    with pytest.raises(ToolError, match="not valid UTF-8"):
        await reg.invoke(
            "replace_text",
            {
                "path": "binary.py",
                "old_text": "x",
                "new_text": "y",
                "expected_sha256": digest,
            },
        )
    with pytest.raises(ToolError, match="escapes workspace"):
        await reg.invoke(
            "replace_text",
            {
                "path": "../escape.py",
                "old_text": "x",
                "new_text": "y",
                "expected_sha256": digest,
            },
        )
    target.write_text("x", encoding="utf-8")
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    with pytest.raises(ToolError, match="would not change"):
        await reg.invoke(
            "replace_text",
            {
                "path": "binary.py",
                "old_text": "x",
                "new_text": "x",
                "expected_sha256": digest,
            },
        )


async def test_invalid_utf8_replacement_preserves_existing_file_and_never_creates_temp(tmp_path):
    target = tmp_path / "a.py"
    raw = b"original"
    target.write_bytes(raw)
    reg = ToolRegistry()
    register_code_tools(reg, workspace=Workspace(root=tmp_path))
    with pytest.raises(ToolError, match="valid UTF-8 replacement text"):
        await reg.invoke(
            "replace_text",
            {
                "path": "a.py",
                "old_text": "original",
                "new_text": "\ud800",
                "expected_sha256": hashlib.sha256(raw).hexdigest(),
            },
        )
    assert target.read_bytes() == raw
    assert list(tmp_path.iterdir()) == [target]


async def test_list_dir_lists_fixture_files(registry: ToolRegistry) -> None:
    entries = await registry.invoke("list_dir", {"path": "."})
    names = {e["path"] for e in entries}
    assert "calc.py" in names
    assert "test_calc.py" in names


async def test_list_dir_of_an_endless_folder_stops_at_the_count_limit(tmp_path, monkeypatch):
    read = 0

    def endless():
        nonlocal read
        while True:
            read += 1
            yield SimpleNamespace(name=f"f{read}", is_dir=lambda **_kwargs: False)

    scandir = MagicMock()
    scandir.return_value.__enter__.side_effect = endless
    monkeypatch.setattr("tools.code.os.scandir", scandir)
    monkeypatch.setattr("tools.code.MAX_LIST_ENTRIES", 2)
    monkeypatch.setattr("tools.code.MAX_COUNTED_ENTRIES", 10)
    reg = ToolRegistry()
    register_code_tools(reg, workspace=Workspace(root=tmp_path))
    with pytest.raises(ToolError, match="exceeded 2 entries"):
        await reg.invoke("list_dir", {})
    assert read == 3 + 11


async def test_tree_respects_depth(registry: ToolRegistry) -> None:
    rows = await registry.invoke("tree", {"path": ".", "depth": 1})
    paths = {r["path"] for r in rows}
    assert "calc.py" in paths
    assert all(int(r["depth"]) <= 1 for r in rows)


async def test_git_status_requires_git_repo(tmp_path: Path) -> None:
    bare = tmp_path / "bare"
    bare.mkdir()
    (bare / "file.txt").write_text("x", encoding="utf-8")
    reg = ToolRegistry()
    register_code_tools(reg, workspace=Workspace(root=bare))
    with pytest.raises(ToolError, match="Not a git repository"):
        await reg.invoke("git_status", {})


@pytest.fixture
def git_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "tracked.txt").write_text("hello", encoding="utf-8")
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "add", "tracked.txt"], cwd=repo, check=True, capture_output=True)
    return repo


async def test_git_status_on_initialized_repo(git_repo: Path) -> None:
    reg = ToolRegistry()
    register_code_tools(reg, workspace=Workspace(root=git_repo))
    result = await reg.invoke("git_status", {})
    assert "tracked.txt" in result["stdout"] or result["stdout"] == ""


@pytest.fixture
def pathspec_repo(git_repo: Path) -> Path:
    for name in ("file[1].py", "file1.py"):
        (git_repo / name).write_text("original\n")
        subprocess.run(["git", "add", "--", name], cwd=git_repo, check=True)
        (git_repo / name).write_text(f"changed {name}\n")
    return git_repo


async def test_git_diff_uses_literal_path_with_glob_characters(pathspec_repo: Path) -> None:
    reg = ToolRegistry()
    register_code_tools(reg, workspace=Workspace(root=pathspec_repo))
    result = await reg.invoke("git_diff", {"path": "file[1].py"})
    assert "+changed file[1].py" in result["stdout"]
    assert "file1.py" not in result["stdout"]


async def test_write_file_jailed_to_workspace(workspace: Workspace, registry: ToolRegistry) -> None:
    result = await registry.invoke(
        "write_file",
        {"path": "new_module.py", "content": "VALUE = 1\n"},
    )
    assert result["path"] == "new_module.py"
    assert (workspace.root / "new_module.py").read_text(encoding="utf-8") == "VALUE = 1\n"


async def test_write_file_rejects_escape(registry: ToolRegistry) -> None:
    with pytest.raises(ToolError, match="escapes workspace"):
        await registry.invoke(
            "write_file",
            {"path": "../../../tmp/evil.py", "content": "x"},
        )


async def test_write_file_invalid_utf8_leaves_workspace_untouched(tmp_path: Path) -> None:
    existing = tmp_path / "existing.txt"
    existing.write_text("original")
    reg = ToolRegistry()
    register_code_tools(reg, workspace=Workspace(root=tmp_path))
    for name in ("existing.txt", "missing/new.txt"):
        with pytest.raises(ToolError, match="valid UTF-8"):
            await reg.invoke("write_file", {"path": name, "content": "\ud800"})
    assert existing.read_text() == "original"
    assert not (tmp_path / "missing").exists()


async def test_run_command_pytest_on_fixture(workspace: Workspace, registry: ToolRegistry) -> None:
    result = await registry.invoke(
        "run_command",
        {"argv": ["pytest", "test_calc.py", "-q"]},
    )
    assert result["argv"] == ["pytest", "test_calc.py", "-q"]
    assert result["success"] is False  # divide bug in fixture


async def test_run_command_keeps_the_pytest_summary_of_a_noisy_run(tmp_path: Path) -> None:
    (tmp_path / "test_noisy.py").write_text(
        "def test_first():\n    print('noise ' * 10_000)\n    assert False\n\n"
        "def test_second():\n    assert 1 == 2, 'the real reason'\n"
    )
    reg = ToolRegistry()
    register_code_tools(reg, workspace=Workspace(root=tmp_path))
    result = await reg.invoke("run_command", {"argv": ["pytest", "-q"]})
    assert result["stdout_truncated"] is True
    assert "def test_first" in result["stdout"]
    assert "FAILED test_noisy.py::test_second - AssertionError: the real reason" in result["stdout"]
    assert "2 failed" in result["stdout"]


async def test_run_command_timeout_shows_where_pytest_was_stuck(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("tools.code.RUN_COMMAND_TIMEOUT_S", 5.0)
    (tmp_path / "test_slow.py").write_text(
        "import time\n\ndef test_ok():\n    pass\n\ndef test_stuck():\n    time.sleep(60)\n"
    )
    reg = ToolRegistry()
    register_code_tools(reg, workspace=Workspace(root=tmp_path))
    with pytest.raises(ToolError) as caught:
        await reg.invoke("run_command", {"argv": ["pytest", "-q"]})
    message = str(caught.value)
    assert message.startswith("Command timed out after 5s\nLast output:\n")
    assert "test_slow.py:7: KeyboardInterrupt" in message


async def test_run_command_timeout_keeps_only_the_end_of_long_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def timed_out(*_args, **_kwargs):
        raise ProcessTimeoutError("Command timed out after 120s", stdout="x" * 9_000, stderr="end")

    monkeypatch.setattr("tools.code.run_process", timed_out)
    reg = ToolRegistry()
    register_code_tools(reg, workspace=Workspace(root=tmp_path))
    with pytest.raises(ToolError) as caught:
        await reg.invoke("run_command", {"argv": ["pytest"]})
    expected = "x" * 3_996 + "\nend"
    assert str(caught.value) == f"Command timed out after 120s\nLast output:\n{expected}"


async def test_run_command_timeout_without_output_is_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def timed_out(*_args, **_kwargs):
        raise ProcessTimeoutError("Command timed out after 120s", stdout="\n")

    monkeypatch.setattr("tools.code.run_process", timed_out)
    reg = ToolRegistry()
    register_code_tools(reg, workspace=Workspace(root=tmp_path))
    with pytest.raises(ToolError, match=r"^Command timed out after 120s$"):
        await reg.invoke("run_command", {"argv": ["pytest"]})


@pytest.mark.parametrize(
    "argv", [["pytest", "test_a.py\r"], ["npm", "run", "test:run", "--", "a\rb"]]
)
async def test_run_command_rejects_carriage_return_before_dispatch(registry, argv, monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("invalid argv reached executable lookup")

    monkeypatch.setattr("tools.code.shutil.which", unexpected)
    with pytest.raises(ToolError, match="single-line"):
        await registry.invoke("run_command", {"argv": argv})


async def test_run_command_rejects_disallowed_executable(registry: ToolRegistry) -> None:
    with pytest.raises(ToolError, match="not allowlisted"):
        await registry.invoke("run_command", {"argv": ["bash", "-c", "echo hi"]})


@pytest.mark.parametrize(
    "argv",
    [
        ["python -m pytest"],
        ['["python", "-m", "pytest"]'],
        ["python**,**-m**,**pytest**"],
        ["bash", "-c", "echo hi"],
    ],
)
async def test_unknown_command_tokens_explain_array_boundaries_without_dispatch(
    registry: ToolRegistry, monkeypatch: pytest.MonkeyPatch, argv: list[str]
) -> None:
    dispatch = AsyncMock()
    monkeypatch.setattr("tools.code.run_process", dispatch)
    original = list(argv)
    with pytest.raises(ToolError, match="Command not allowlisted") as error:
        await registry.invoke("run_command", {"argv": argv})
    assert 'Example: {"argv": ["python", "-m", "pytest"]}' in str(error.value)
    assert "No command ran; arguments were not split or rewritten." in str(error.value)
    assert argv == original
    dispatch.assert_not_awaited()


@pytest.mark.parametrize(
    "argv",
    ['["python", "-m", "pytest"]', '["python",', "python -m pytest"],
)
async def test_string_argv_feedback_rejects_before_dispatch_and_accepts_list_retry(
    registry: ToolRegistry, monkeypatch: pytest.MonkeyPatch, argv: str
) -> None:
    dispatch = AsyncMock(
        return_value=ProcessResult(
            argv=["python", "-m", "pytest"],
            exit_code=0,
            stdout="passed",
            stderr="",
            stdout_truncated=False,
            stderr_truncated=False,
        )
    )
    monkeypatch.setattr("tools.code.run_process", dispatch)
    with pytest.raises(ToolError, match="Resend argv as a JSON array") as error:
        await registry.invoke("run_command", {"argv": argv})
    assert 'Example: {"argv": ["python", "-m", "pytest"]}' in str(error.value)
    assert "configured project check's exact tokens" in str(error.value)
    dispatch.assert_not_awaited()

    corrected = ["python", "-m", "pytest"]
    result = await registry.invoke("run_command", {"argv": corrected})
    assert result["success"] is True
    dispatch.assert_awaited_once()
    assert dispatch.call_args.args[0] == corrected


@pytest.mark.parametrize("root", ["python", "python3"])
@pytest.mark.parametrize("args", [[], ["-c", "print(1)"], ["script.py"], ["-m", "unittest"]])
async def test_python_commands_retain_pytest_module_restriction(
    registry: ToolRegistry, root: str, args: list[str]
) -> None:
    with pytest.raises(ToolError, match=f"{root} is only allowed as"):
        await registry.invoke("run_command", {"argv": [root, *args]})


async def test_python3_alias_uses_python_environment_and_preserves_requested_argv(
    tmp_path: Path,
) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    # A different python3 executable must not be selected by the alias.
    (bin_dir / "python3").write_text("not an executable interpreter", encoding="utf-8")
    (bin_dir / "python3").chmod(0o755)
    (tmp_path / "test_ok.py").write_text("def test_ok():\n    assert True\n", encoding="utf-8")
    reg = ToolRegistry()
    register_code_tools(
        reg,
        workspace=Workspace(root=tmp_path),
        command_env={
            "PATH": os.pathsep.join((str(bin_dir), os.environ.get("PATH", ""))),
            "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
        },
    )
    requested = ["python3", "-m", "pytest", "-q", "test_ok.py"]
    result = await reg.invoke("run_command", {"argv": requested})
    assert result["success"] is True
    assert result["argv"] == ["python", *requested[1:]]
    assert requested[0] == "python3"


def test_build_code_tools_exposes_every_tool(workspace: Workspace) -> None:
    names = {t.name for t in build_code_tools(workspace)}
    assert names == {
        "read_file",
        "grep_repo",
        "list_dir",
        "tree",
        "git_status",
        "git_diff",
        "emit_plan",
        "write_file",
        "replace_text",
        "run_command",
    }


async def test_emit_plan_records_steps_in_tool_trace(registry: ToolRegistry) -> None:
    result = await registry.invoke(
        "emit_plan",
        {
            "steps": ["Read calc.py", "Fix divide", "Run pytest"],
            "summary": "Bugfix divide test",
        },
    )
    assert result["step_count"] == 3
    assert result["steps"] == ["Read calc.py", "Fix divide", "Run pytest"]
    assert result["summary"] == "Bugfix divide test"


async def test_emit_plan_rejects_empty_steps(registry: ToolRegistry) -> None:
    with pytest.raises(ToolError, match="non-empty step"):
        await registry.invoke("emit_plan", {"steps": ["  ", ""]})


@pytest.mark.parametrize("invalid", [b"\xff", b"\xc3", b"\xed\xa0\x80"])
async def test_read_file_refuses_invented_text_for_invalid_utf8(tmp_path, invalid):
    raw = b"valid first\n" + invalid + b"\nvalid last\n"
    path = tmp_path / "source.py"
    path.write_bytes(raw)
    registry = ToolRegistry()
    register_code_tools(registry, workspace=Workspace(root=tmp_path))
    with pytest.raises(ToolError, match="Selected line 2 is not valid UTF-8"):
        await registry.invoke("read_file", {"path": "source.py"})
    valid = await registry.invoke(
        "read_file", {"path": "source.py", "start_line": 3, "end_line": 3}
    )
    assert valid["content"] == "valid last"
    assert valid["sha256"] == hashlib.sha256(raw).hexdigest()
    assert valid["total_lines"] == 3
    assert path.read_bytes() == raw


async def test_read_file_preserves_real_unicode_replacement_character(tmp_path):
    text = "é = '�'\n"
    (tmp_path / "unicode.py").write_text(text, encoding="utf-8")
    registry = ToolRegistry()
    register_code_tools(registry, workspace=Workspace(root=tmp_path))
    result = await registry.invoke("read_file", {"path": "unicode.py"})
    assert result["content"] == text.removesuffix("\n")


@pytest.mark.parametrize(
    "raw,expected",
    [
        (b"first\r\nsecond\r\n", "first\r\nsecond"),
        (b"first\nsecond\r\nthird\n", "first\nsecond\r\nthird"),
        (b"first\r\nsecond", "first\r\nsecond"),
        (b"literal\r", "literal\r"),
    ],
)
async def test_read_file_preserves_internal_and_literal_carriage_returns(tmp_path, raw, expected):
    path = tmp_path / "source.txt"
    path.write_bytes(raw)
    registry = ToolRegistry()
    register_code_tools(registry, workspace=Workspace(root=tmp_path))
    result = await registry.invoke("read_file", {"path": "source.txt"})
    assert result["content"] == expected
    assert result["sha256"] == hashlib.sha256(raw).hexdigest()
    assert path.read_bytes() == raw


async def test_replace_text_names_windows_line_breaks_as_the_mismatch(tmp_path):
    path = tmp_path / "windows.py"
    raw = b"def a():\r\n    return 1\r\n\r\ndef b():\r\n    return 2\r\n"
    path.write_bytes(raw)
    registry = ToolRegistry()
    register_code_tools(registry, workspace=Workspace(root=tmp_path))
    edit = {
        "path": path.name,
        "old_text": "def a():\n    return 1",
        "new_text": "def a():\n    return 5",
        "expected_sha256": hashlib.sha256(raw).hexdigest(),
    }
    with pytest.raises(ToolError) as caught:
        await registry.invoke("replace_text", edit)
    message = str(caught.value)
    assert "Windows line breaks (carriage return plus newline)" in message
    # The model reads this as JSON. A spelled-out escape would arrive doubled, and copying it
    # into an edit would write backslashes into the file.
    assert "\\" not in message
    assert path.read_bytes() == raw

    edit |= {key: edit[key].replace("\n", "\r\n") for key in ("old_text", "new_text")}
    await registry.invoke("replace_text", edit)
    assert path.read_bytes() == raw.replace(b"return 1", b"return 5")


async def test_read_span_is_exact_multiline_edit_evidence_on_crlf_file(tmp_path):
    path = tmp_path / "source.py"
    raw = b"a = 1\r\nb = 2\r\nuser = 3\r\n"
    path.write_bytes(raw)
    registry = ToolRegistry()
    register_code_tools(registry, workspace=Workspace(root=tmp_path))
    read = await registry.invoke("read_file", {"path": "source.py", "start_line": 1, "end_line": 2})
    assert read["content"] == "a = 1\r\nb = 2"
    await registry.invoke(
        "replace_text",
        {
            "path": "source.py",
            "old_text": read["content"],
            "new_text": read["content"].replace("b = 2", "b = 20"),
            "expected_sha256": read["sha256"],
        },
    )
    assert path.read_bytes() == b"a = 1\r\nb = 20\r\nuser = 3\r\n"


@pytest.mark.parametrize("size", [32, 33])
async def test_replace_text_scan_exact_limit_and_overflow(tmp_path, monkeypatch, size):
    from contextlib import contextmanager

    import tools.code as code

    monkeypatch.setattr(code, "MAX_READ_SCAN_BYTES", 32)
    path = tmp_path / "source.txt"
    raw = b"x" * size
    path.write_bytes(raw)
    reads = []
    original_open = code._open_regular_file

    @contextmanager
    def tracked_open(target):
        with original_open(target) as stream:

            class Reader:
                def read(self, count):
                    reads.append(count)
                    return stream.read(count)

                def fileno(self):
                    return stream.fileno()

            yield Reader()

    monkeypatch.setattr(code, "_open_regular_file", tracked_open)
    registry = ToolRegistry()
    register_code_tools(registry, workspace=Workspace(root=tmp_path))
    args = {
        "path": "source.txt",
        "old_text": raw.decode(),
        "new_text": "y",
        "expected_sha256": hashlib.sha256(raw).hexdigest(),
    }
    if size == 33:
        with pytest.raises(ToolError, match="whole-file scan exceeds 32 bytes"):
            await registry.invoke("replace_text", args)
        assert path.read_bytes() == raw and reads == [33]
    else:
        await registry.invoke("replace_text", args)
        assert path.read_bytes() == b"y" and reads == [33, 33]
    assert list(tmp_path.iterdir()) == [path]


async def test_replace_text_final_scan_overflow_preserves_later_content_and_cleans_temp(
    tmp_path, monkeypatch
):
    import tools.code as code

    monkeypatch.setattr(code, "MAX_READ_SCAN_BYTES", 32)
    path = tmp_path / "source.txt"
    raw = b"original"
    path.write_bytes(raw)
    later = b"later user work" * 4
    original_chmod = code.os.chmod

    def grow_during_preparation(target, mode):
        path.write_bytes(later)
        original_chmod(target, mode)

    monkeypatch.setattr(code.os, "chmod", grow_during_preparation)
    registry = ToolRegistry()
    register_code_tools(registry, workspace=Workspace(root=tmp_path))
    with pytest.raises(ToolError, match="whole-file scan exceeds 32 bytes"):
        await registry.invoke(
            "replace_text",
            {
                "path": "source.txt",
                "old_text": "original",
                "new_text": "edited",
                "expected_sha256": hashlib.sha256(raw).hexdigest(),
            },
        )
    assert path.read_bytes() == later
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.skipif(os.name != "posix", reason="requires POSIX no-follow open")
async def test_replace_text_rejects_link_swap_before_initial_scan(tmp_path, monkeypatch):
    import tools.code as code

    repo = tmp_path / "repo"
    repo.mkdir()
    path = repo / "source.txt"
    path.write_bytes(b"original")
    outside = tmp_path / "outside.txt"
    outside.write_bytes(b"outside user work")
    original_open = code._open_regular_file

    def swapped_open(target):
        target.unlink()
        target.symlink_to(outside)
        return original_open(target)

    monkeypatch.setattr(code, "_open_regular_file", swapped_open)
    registry = ToolRegistry()
    register_code_tools(registry, workspace=Workspace(root=repo))
    with pytest.raises(ToolError):
        await registry.invoke(
            "replace_text",
            {
                "path": "source.txt",
                "old_text": "original",
                "new_text": "edited",
                "expected_sha256": hashlib.sha256(b"original").hexdigest(),
            },
        )
    assert outside.read_bytes() == b"outside user work"
    assert path.is_symlink()


@pytest.mark.skipif(os.name != "posix", reason="POSIX mode bits")
@pytest.mark.parametrize("mode", [0o600, 0o755])
async def test_exact_edit_preserves_initial_private_or_executable_mode(tmp_path, mode):
    import stat

    path = tmp_path / "source.txt"
    path.write_bytes(b"original")
    path.chmod(mode)
    registry = ToolRegistry()
    register_code_tools(registry, workspace=Workspace(root=tmp_path))
    await registry.invoke(
        "replace_text",
        {
            "path": "source.txt",
            "old_text": "original",
            "new_text": "edited",
            "expected_sha256": hashlib.sha256(b"original").hexdigest(),
        },
    )
    assert path.read_bytes() == b"edited"
    assert stat.S_IMODE(path.stat().st_mode) == mode


@pytest.mark.skipif(os.name != "posix", reason="POSIX mode bits")
async def test_exact_edit_rejects_permission_change_during_preparation(tmp_path, monkeypatch):
    import stat

    import tools.code as code

    path = tmp_path / "source.txt"
    path.write_bytes(b"original")
    path.chmod(0o755)
    original_chmod = code.os.chmod

    def later_user_permission_change(target, mode):
        original_chmod(target, mode)
        original_chmod(path, 0o600)

    monkeypatch.setattr(code.os, "chmod", later_user_permission_change)
    registry = ToolRegistry()
    register_code_tools(registry, workspace=Workspace(root=tmp_path))
    with pytest.raises(ToolError, match="File permissions changed during replacement"):
        await registry.invoke(
            "replace_text",
            {
                "path": "source.txt",
                "old_text": "original",
                "new_text": "edited",
                "expected_sha256": hashlib.sha256(b"original").hexdigest(),
            },
        )
    assert path.read_bytes() == b"original"
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize(
    ("argv", "suggested"),
    [
        (["python3", "test_a.py"], ["python3", "-m", "pytest", "test_a.py"]),
        (["python", "./tests/b_test.py", "-v"], ["python", "-m", "pytest", "tests/b_test.py"]),
        (["python3", "-m", "unittest", "test_a.py"], ["python3", "-m", "pytest", "test_a.py"]),
        (["python3", "-m", "unittest"], ["python3", "-m", "pytest"]),
        (["python3", "app.py"], ["python3", "-m", "pytest"]),
        (["python3", "test_missing.py"], ["python3", "-m", "pytest"]),
        (["python3", "../test_outside.py"], ["python3", "-m", "pytest"]),
        (["python3", "-c", "print(1)"], ["python3", "-m", "pytest"]),
        (["python3", "-c", "import a\nprint(a)"], ["python3", "-m", "pytest"]),
        (["python3", "-c", "x = 1\n# test_a.py"], ["python3", "-m", "pytest"]),
        (["python3"], ["python3", "-m", "pytest"]),
    ],
)
async def test_blocked_python_command_names_a_pytest_command_that_runs(
    tmp_path: Path, argv: list[str], suggested: list[str]
) -> None:
    root = tmp_path / "repo"
    (root / "tests").mkdir(parents=True)
    marker = root / "ran"
    test_source = "def test_ok():\n    pass\n"
    (root / "test_a.py").write_text(test_source, encoding="utf-8")
    (root / "tests" / "b_test.py").write_text(test_source, encoding="utf-8")
    (root / "app.py").write_text(f"open({str(marker)!r}, 'w')\n", encoding="utf-8")
    (tmp_path / "test_outside.py").write_text(test_source, encoding="utf-8")
    reg = ToolRegistry()
    register_code_tools(reg, workspace=Workspace(root=root))

    with pytest.raises(ToolError, match=f"{argv[0]} is only allowed as") as error:
        await reg.invoke("run_command", {"argv": argv})
    message = str(error.value)
    assert "No command ran. To run the tests, call run_command" in message
    assert not marker.exists()
    command = json.loads(message[message.index("{") :])
    assert command == {"argv": suggested}
    assert (await reg.invoke("run_command", command))["success"] is True


@pytest.mark.parametrize("name", ["@a_test.py", "-a_test.py", "test_a\nb.py", "test_loop.py"])
async def test_blocked_python_command_never_suggests_an_unsafe_path(
    tmp_path: Path, name: str
) -> None:
    target = tmp_path / name
    if name == "test_loop.py":
        target.symlink_to(target)
    else:
        target.write_text("", encoding="utf-8")
    reg = ToolRegistry()
    register_code_tools(reg, workspace=Workspace(root=tmp_path))
    with pytest.raises(ToolError, match="is only allowed as") as error:
        await reg.invoke("run_command", {"argv": ["python3", name]})
    assert str(error.value).endswith('{"argv": ["python3", "-m", "pytest"]}')
    assert str(tmp_path) not in str(error.value)


@pytest.mark.parametrize("token", ["", "a\nb", "a\x00b"])
async def test_run_command_still_rejects_malformed_pytest_tokens(
    tmp_path: Path, token: str
) -> None:
    reg = ToolRegistry()
    register_code_tools(reg, workspace=Workspace(root=tmp_path))
    with pytest.raises(ToolError, match="non-empty single-line strings"):
        await reg.invoke("run_command", {"argv": ["python3", "-m", "pytest", token]})


async def test_write_file_cannot_plant_a_git_hook_with_another_letter_case(tmp_path: Path) -> None:
    hooks = tmp_path / ".git" / "hooks"
    hooks.mkdir(parents=True)
    reg = ToolRegistry()
    register_code_tools(reg, workspace=Workspace(root=tmp_path))
    with pytest.raises(ToolError, match="Path is ignored"):
        await reg.invoke("write_file", {"path": ".GIT/hooks/pre-commit", "content": "exit 0"})
    assert os.listdir(hooks) == []
    assert os.listdir(tmp_path) == [".git"]
