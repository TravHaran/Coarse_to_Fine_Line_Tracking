"""Command-line interface for the V11 coarse-to-fine line tracker."""

import argparse
import sys
from pathlib import Path
from time import perf_counter

from .coarse_to_fine import CoarseToFineEngine
from .git_diff import GitDiffError
from .normalize import normalize_file


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Track source lines between two file versions")
    parser.add_argument("old_file", type=Path, help="path to the original file")
    parser.add_argument("new_file", type=Path, help="path to the modified file")
    parser.add_argument("--verbose", action="store_true", help="show unmatched lines and timing")
    args = parser.parse_args(argv)

    for label, path in (("Original", args.old_file), ("Modified", args.new_file)):
        if not path.is_file():
            print(f"{label} file does not exist: {path}", file=sys.stderr)
            return 2

    try:
        start = perf_counter()
        old_lines = normalize_file(str(args.old_file))
        new_lines = normalize_file(str(args.new_file))
        mapping, unmatched_old, unmatched_new = CoarseToFineEngine().diff(old_lines, new_lines)
        elapsed = perf_counter() - start
    except (OSError, UnicodeError, GitDiffError, ValueError) as error:
        print(f"Unable to compare files: {error}", file=sys.stderr)
        return 2

    print("Old file line    New file line")
    for old_line in range(1, len(old_lines) + 1):
        print(f"{old_line:<17}{mapping.get(old_line, -1)}")

    if args.verbose:
        print(f"\nMatched old lines: {len(mapping)}")
        print(f"Unmatched old lines: {unmatched_old}")
        print(f"Unclaimed new lines: {unmatched_new}")
        print(f"Total execution time: {elapsed * 1000:.3f} ms")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
