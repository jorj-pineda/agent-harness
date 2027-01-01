"""Content snapshots of a workspace and the file changes between two snapshots.

A snapshot hashes every non-ignored file, so comparing two snapshots reports
content changes from any source: file tools, commands, or concurrent edits by
another process. It cannot attribute a change to its author.
"""

from __future__ import annotations

import difflib
import hashlib
import json
import os
import stat as stat_module
from collections.abc import Iterable
from dataclasses import dataclass, field
from fnmatch import fnmatchcase
from io import StringIO
from pathlib import Path

from .core import DEFAULT_IGNORE_GLOBS, WorkspaceError, is_env_name


class SnapshotLimitError(WorkspaceError):
    """Raised when a workspace is too large to snapshot within the given limits."""


@dataclass(frozen=True)
class WorkspaceChanges:
    added: tuple[str, ...]
    modified: tuple[str, ...]
    deleted: tuple[str, ...]


@dataclass
class TextCapture:
    """Bounded, ephemeral text retained from the same read as each fingerprint."""

    max_file_bytes: int
    max_bytes: int
    texts: dict[str, str] = field(default_factory=dict)
    omitted: dict[str, str] = field(default_factory=dict)
    bytes_used: int = 0


@dataclass(frozen=True)
class FileDiff:
    path: str
    diff: str = ""
    reason: str | None = None


_DEFAULT_IGNORE_FOLDED = frozenset(name.casefold() for name in DEFAULT_IGNORE_GLOBS)
_GLOB_CHARS = frozenset("*?[")


def _compile_ignore(patterns: Iterable[str]) -> tuple[frozenset[str], tuple[str, ...]]:
    literals: list[str] = []
    globs: list[str] = []
    for pattern in patterns:
        folded = pattern.casefold()
        if any(ch in _GLOB_CHARS for ch in folded):
            globs.append(folded)
        else:
            literals.append(folded)
    return frozenset(literals), tuple(globs)


def _is_ignored(name: str, literals: frozenset[str], globs: tuple[str, ...]) -> bool:
    folded = name.casefold()
    return folded in literals or any(fnmatchcase(folded, pattern) for pattern in globs)


def _is_env_relative(relative: str) -> bool:
    return any(is_env_name(part) for part in relative.split("/"))


def _hash_file(
    path: Path, capture_bytes: int | None, *, max_read_bytes: int | None = None
) -> tuple[str, bytes | None, int]:
    digest = hashlib.sha256()
    content: bytearray | None = bytearray() if capture_bytes is not None else None
    # Do not follow a file replaced by a symlink between enumeration and opening.
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))
    with os.fdopen(fd, "rb") as stream:
        opened_stat = os.fstat(stream.fileno())
        if not stat_module.S_ISREG(opened_stat.st_mode):
            raise OSError("Snapshot entry is no longer a regular file")
        bytes_read = 0
        while True:
            read_size = 64 * 1024
            if max_read_bytes is not None:
                read_size = min(read_size, max_read_bytes - bytes_read + 1)
            chunk = stream.read(read_size)
            if not chunk:
                break
            bytes_read += len(chunk)
            if max_read_bytes is not None and bytes_read > max_read_bytes:
                raise SnapshotLimitError("File grew beyond its bounded snapshot read")
            digest.update(chunk)
            if content is not None and capture_bytes is not None:
                if len(content) + len(chunk) <= capture_bytes:
                    content.extend(chunk)
                else:
                    content = None
    return (
        digest.hexdigest(),
        bytes(content) if content is not None else None,
        stat_module.S_IMODE(opened_stat.st_mode),
    )


def snapshot(
    root: Path,
    *,
    ignore: Iterable[str],
    max_files: int = 0,
    max_bytes: int = 0,
    text_capture: TextCapture | None = None,
    strict: bool = False,
    file_modes: dict[str, int] | None = None,
    ignored_entries: dict[str, str] | None = None,
) -> dict[str, str]:
    """Map repo-relative POSIX paths to content fingerprints.

    Symlinks are not followed; a link is fingerprinted by its target string.
    Unreadable files are fingerprinted by size and mtime. Nonzero limits raise
    `SnapshotLimitError` before hashing more than they allow.
    Strict mode rejects missing roots, traversal/read failures, vanished files,
    and special file types rather than silently recording incomplete evidence.
    An optional fresh `TextCapture` retains bounded UTF-8 content alongside hashes;
    omitted text does not prevent path tracking. Optional file_modes records regular-file
    permission bits from the same open descriptor as the content read (no symlink modes).
    Optional ignored_entries records only lstat metadata hashes for the fixed default
    ignored names at the root, when also excluded by ignore. It never reads contents
    or follows symlinks; metadata equality cannot establish subtree equality.
    This is not an atomic snapshot.
    """
    if strict and not root.is_dir():
        raise OSError("Workspace root is not a directory")

    def walk_error(error: OSError) -> None:
        if strict:
            raise error

    ignore_literals, ignore_globs = _compile_ignore(ignore)
    has_nofollow = hasattr(os, "O_NOFOLLOW")
    root_str = os.fspath(root)
    fingerprints: dict[str, str] = {}
    total_bytes = 0
    for directory, dirs, files in os.walk(root_str, followlinks=False, onerror=walk_error):
        is_root = directory == root_str
        rel_prefix = (
            "" if is_root else os.path.relpath(directory, root_str).replace(os.sep, "/") + "/"
        )
        if ignored_entries is not None and is_root:
            for name in sorted(
                entry for entry in (*dirs, *files) if entry.casefold() in _DEFAULT_IGNORE_FOLDED
            ):
                if not _is_ignored(name, ignore_literals, ignore_globs):
                    continue
                # Fixed names keep this extra work bounded. lstat never follows links,
                # and failure must not become a claim of unchanged metadata.
                info = (root / name).lstat()
                metadata = (
                    info.st_dev,
                    info.st_ino,
                    info.st_mode,
                    info.st_size,
                    info.st_mtime_ns,
                    info.st_ctime_ns,
                    info.st_nlink,
                )
                ignored_entries[name] = hashlib.sha256(
                    json.dumps(metadata, separators=(",", ":")).encode()
                ).hexdigest()
        dirs[:] = sorted(
            name for name in dirs if not _is_ignored(name, ignore_literals, ignore_globs)
        )
        entries = [name for name in dirs if os.path.islink(os.path.join(directory, name))]
        entries += [name for name in files if not _is_ignored(name, ignore_literals, ignore_globs)]
        for name in sorted(entries):
            full_path = os.path.join(directory, name)
            relative = f"{rel_prefix}{name}"
            if max_files and len(fingerprints) >= max_files:
                raise SnapshotLimitError(f"Workspace has more than {max_files} tracked files")
            try:
                entry_stat = os.lstat(full_path)
            except FileNotFoundError:
                if strict:
                    raise
                continue
            if stat_module.S_ISLNK(entry_stat.st_mode):
                fingerprints[relative] = f"symlink:{os.readlink(full_path)}"
                if text_capture is not None:
                    text_capture.omitted[relative] = "Symlink content is not captured"
                continue
            if not stat_module.S_ISREG(entry_stat.st_mode):
                if strict:
                    raise OSError("Workspace contains an unsupported file type")
                continue
            total_bytes += entry_stat.st_size
            if max_bytes and total_bytes > max_bytes:
                raise SnapshotLimitError(f"Workspace has more than {max_bytes} tracked bytes")
            try:
                limit: int | None = None
                if text_capture is not None:
                    if _is_env_relative(relative):
                        text_capture.omitted[relative] = "Environment file content is not captured"
                    elif not has_nofollow:
                        text_capture.omitted[relative] = "Safe text capture unavailable on this OS"
                    else:
                        limit = min(
                            text_capture.max_file_bytes,
                            text_capture.max_bytes - text_capture.bytes_used,
                        )
                path = Path(full_path)
                fingerprint, content, mode = (
                    _hash_file(path, limit, max_read_bytes=entry_stat.st_size)
                    if strict
                    else _hash_file(path, limit)
                )
                fingerprints[relative] = fingerprint
                if file_modes is not None:
                    file_modes[relative] = mode
                if text_capture is not None and limit is not None:
                    if content is None:
                        text_capture.omitted[relative] = "Text capture byte limit exceeded"
                    else:
                        try:
                            text = content.decode("utf-8")
                            if "\0" in text:
                                raise UnicodeError("Binary content")
                        except UnicodeError:
                            text_capture.omitted[relative] = "Binary or non-UTF-8 content"
                        else:
                            text_capture.texts[relative] = text
                            text_capture.bytes_used += len(content)
            except FileNotFoundError:
                if strict:
                    raise
                continue
            except OSError:
                if strict:
                    raise
                fingerprints[relative] = f"unreadable:{entry_stat.st_size}:{entry_stat.st_mtime_ns}"
                if text_capture is not None:
                    text_capture.omitted[relative] = "File content could not be read safely"
    return fingerprints


def compare(before: dict[str, str], after: dict[str, str]) -> WorkspaceChanges:
    return WorkspaceChanges(
        added=tuple(sorted(after.keys() - before.keys())),
        modified=tuple(
            sorted(path for path in after.keys() & before.keys() if after[path] != before[path])
        ),
        deleted=tuple(sorted(before.keys() - after.keys())),
    )


def review_diffs(
    changes: WorkspaceChanges, before: TextCapture, after: TextCapture, *, max_bytes: int
) -> list[FileDiff]:
    """Return complete per-file unified diffs, or an explicit omission reason.

    This is a content review, not an apply/revert patch or an author attribution.
    An omitted large diff does not prevent later small files from being shown.
    """
    results: list[FileDiff] = []
    remaining = max_bytes
    added, deleted = set(changes.added), set(changes.deleted)
    for path in sorted((*changes.added, *changes.modified, *changes.deleted)):
        reason = before.omitted.get(path) or after.omitted.get(path)
        if reason:
            results.append(FileDiff(path=path, reason=reason))
            continue
        old = "" if path in added else before.texts[path]
        new = "" if path in deleted else after.texts[path]
        if not old and not new:
            results.append(FileDiff(path=path, reason="Empty file added or deleted"))
            continue
        old_label = "/dev/null" if path in added else f"a/{path}"
        new_label = "/dev/null" if path in deleted else f"b/{path}"
        labels = [
            json.dumps(label) if any(c in label for c in '\t\r\n"\\') else label
            for label in (old_label, new_label)
        ]
        parts: list[str] = []
        size = 0
        for line in difflib.unified_diff(
            list(StringIO(old, newline="\n")),
            list(StringIO(new, newline="\n")),
            fromfile=labels[0],
            tofile=labels[1],
        ):
            if not line.endswith("\n"):
                line += "\n\\ No newline at end of file\n"
            size += len(line.encode("utf-8"))
            if size > remaining:
                reason = "Diff output byte limit exceeded"
                break
            parts.append(line)
        if reason:
            results.append(FileDiff(path=path, reason=reason))
        else:
            remaining -= size
            results.append(FileDiff(path=path, diff="".join(parts)))
    return results
