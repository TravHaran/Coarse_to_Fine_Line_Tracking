"""Deterministic Git diff subprocess wrapper and unified-hunk parser.

The parser recovers equal runs between zero-context hunks and reports each
changed region separately. All public line positions are one-based; empty
hunk sides are represented by empty line-number tuples.
"""

from __future__ import annotations

import os
import re
import subprocess
import tempfile
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

DIFF_ALGORITHMS = ("myers", "minimal", "patience", "histogram")
_HUNK_HEADER = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


class GitDiffError(RuntimeError):
    """Git is missing or failed to produce a valid comparison."""


@dataclass(frozen=True)
class ChangedRegion:
    """Old and new one-based line numbers covered by a unified-diff hunk."""

    old_lines: tuple[int, ...]
    new_lines: tuple[int, ...]


@dataclass(frozen=True)
class ParsedDiff:
    """Exact unchanged mappings and changed line regions from a diff."""

    mapping: dict[int, int]
    regions: tuple[ChangedRegion, ...]


def parse_unified_diff(
    diff_text: str,
    old_line_count: int,
    new_line_count: int,
) -> ParsedDiff:
    """Parse zero-context unified diff hunk coordinates.

    Hunk headers carry the old/new ranges, including zero-length insertion or
    deletion ranges. Text lines (including ``\\ No newline at end of file``)
    are deliberately not used to calculate positions. Equal line runs between
    hunks and at the file tails are included in ``mapping``.
    """
    hunks: list[tuple[int, int, int, int]] = []
    for line in diff_text.splitlines():
        match = _HUNK_HEADER.match(line)
        if match:
            old_start, old_count, new_start, new_count = match.groups()
            hunks.append(
                (
                    int(old_start),
                    int(old_count) if old_count is not None else 1,
                    int(new_start),
                    int(new_count) if new_count is not None else 1,
                )
            )

    mapping: dict[int, int] = {}
    regions: list[ChangedRegion] = []
    old_cursor = 0
    new_cursor = 0

    def map_equal_run(old_end: int, new_end: int) -> None:
        nonlocal old_cursor, new_cursor
        old_gap = old_end - old_cursor
        new_gap = new_end - new_cursor
        if old_gap != new_gap or old_gap < 0:
            raise GitDiffError("Unified diff hunks have inconsistent unchanged-line ranges")
        for offset in range(old_gap):
            mapping[old_cursor + offset + 1] = new_cursor + offset + 1
        old_cursor = old_end
        new_cursor = new_end

    for old_start, old_count, new_start, new_count in hunks:
        old_index = old_start if old_count == 0 else old_start - 1
        new_index = new_start if new_count == 0 else new_start - 1
        map_equal_run(old_index, new_index)
        old_line_numbers = tuple(range(old_index + 1, old_index + old_count + 1))
        new_line_numbers = tuple(range(new_index + 1, new_index + new_count + 1))
        regions.append(ChangedRegion(old_line_numbers, new_line_numbers))
        old_cursor = old_index + old_count
        new_cursor = new_index + new_count

    map_equal_run(old_line_count, new_line_count)
    if old_cursor != old_line_count or new_cursor != new_line_count:
        raise GitDiffError("Unified diff hunk ranges exceed the supplied file lengths")
    return ParsedDiff(mapping, tuple(regions))


def _git_environment() -> dict[str, str]:
    env = os.environ.copy()
    env.update(
        {
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_CONFIG_GLOBAL": os.devnull,
            "GIT_CONFIG_SYSTEM": os.devnull,
            "GIT_PAGER": "cat",
            "GIT_TERMINAL_PROMPT": "0",
            "LC_ALL": "C",
        }
    )
    return env


def _write_lines(path: Path, lines: Iterable[str]) -> None:
    materialized = list(lines)
    if any("\n" in line or "\r" in line for line in materialized):
        raise ValueError("Each diff input item must contain exactly one logical line")
    path.write_text("\n".join(materialized) + ("\n" if materialized else ""), encoding="utf-8")


def git_diff(
    old_lines: list[str],
    new_lines: list[str],
    algorithm: str = "myers",
) -> ParsedDiff:
    """Run Git's no-index diff and parse its unchanged mappings and hunks.

    Return codes 0 and 1 are normal (identical and different respectively).
    Other statuses are surfaced as :class:`GitDiffError`. Temporary files and
    their directory are removed automatically.
    """
    if algorithm not in DIFF_ALGORITHMS:
        raise ValueError(f"Unsupported Git diff algorithm {algorithm!r}")

    with tempfile.TemporaryDirectory(prefix="comp3110-diff-") as temporary_dir:
        root = Path(temporary_dir)
        old_path = root / "old.txt"
        new_path = root / "new.txt"
        _write_lines(old_path, old_lines)
        _write_lines(new_path, new_lines)
        command = [
            "git",
            "diff",
            "--no-index",
            "--no-color",
            "--no-ext-diff",
            "--no-textconv",
            "--unified=0",
            f"--diff-algorithm={algorithm}",
            "--",
            str(old_path),
            str(new_path),
        ]
        try:
            completed = subprocess.run(
                command,
                cwd=temporary_dir,
                env=_git_environment(),
                check=False,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
        except OSError as error:
            raise GitDiffError(f"Unable to execute Git diff: {error}") from error
        if completed.returncode not in (0, 1):
            message = completed.stderr.strip() or completed.stdout.strip()
            raise GitDiffError(
                f"Git diff failed with exit status {completed.returncode}: {message}"
            )
        return parse_unified_diff(completed.stdout, len(old_lines), len(new_lines))
