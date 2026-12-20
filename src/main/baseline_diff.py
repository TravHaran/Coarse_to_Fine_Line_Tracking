"""SequenceMatcher-based exact-line diff baseline.

Input lines must already be normalized. SequenceMatcher with ``autojunk=False``
finds ordered exact matching blocks; it does not identify moved or modified
lines as matches. Reordered blocks can therefore be left unmatched, and
repeated lines may be paired differently than human ground truth. Matching is
intended as a conservative first stage, not as the final correspondence system.
"""

from difflib import SequenceMatcher

from .diff_engine import DiffResult, complete_result


class BaselineDiffEngine:
    """An interchangeable diff engine backed by ``difflib.SequenceMatcher``."""

    def diff(self, old_lines: list[str], new_lines: list[str]) -> DiffResult:
        """Return exact matching lines with one-based indices.

        ``unmatched_old`` and ``unmatched_new`` describe unresolved lines only;
        callers must not treat them as confirmed deletions or insertions.
        """
        matcher = SequenceMatcher(None, old_lines, new_lines, autojunk=False)
        mapping: dict[int, int] = {}

        for block in matcher.get_matching_blocks():
            for offset in range(block.size):
                mapping[block.a + offset + 1] = block.b + offset + 1

        return complete_result(mapping, old_lines, new_lines)


def diff_lines(old_lines: list[str], new_lines: list[str]) -> DiffResult:
    """Convenience function for the baseline engine."""
    return BaselineDiffEngine().diff(old_lines, new_lines)
