"""Shared interface and result validation for interchangeable diff engines.

Engines receive normalized source lines and return one-based line numbers. An
unmatched line is unresolved, not a confirmed deletion or insertion.
"""

from __future__ import annotations

from typing import Protocol

DiffResult = tuple[dict[int, int], list[int], list[int]]


class DiffEngine(Protocol):
    """Protocol implemented by all line-diff algorithms."""

    def diff(self, old_lines: list[str], new_lines: list[str]) -> DiffResult:
        """Return mappings, unmatched old lines, and unmatched new lines."""

def validate_consolidations(
    mapping: dict[int, int],
    old_lines: list[str],
    new_lines: list[str]
) -> None:

    from collections import defaultdict
    from .token_judges import tokenize_line

    destinations = defaultdict(list)

    # Group original lines by destination
    for old_line, new_line in mapping.items():
        destinations[new_line].append(old_line)

    for destination, sources in destinations.items():

        # Ordinary one-to-one mapping
        if len(sources) == 1:
            continue

        sources.sort()

        # Require consecutive original lines
        expected_sources = list(
            range(sources[0], sources[-1] + 1)
        )

        if sources != expected_sources:
            raise ValueError(
                f"Non-contiguous consolidation "
                f"at destination {destination}"
            )

        # Reconstruct the original token sequence
        combined_tokens = []

        for source in sources:

            tokens = tokenize_line(old_lines[source - 1])

            if not tokens:
                raise ValueError(
                    f"Empty line in consolidation "
                    f"at source {source}"
                )

            combined_tokens.extend(tokens)

        # Tokenize the destination
        target_tokens = tokenize_line(
            new_lines[destination - 1]
        )

        # Require exact token-sequence equality
        if combined_tokens != target_tokens:
            raise ValueError(
                f"Invalid consolidation at "
                f"destination {destination}"
            )
            
def validate_result(
    result: DiffResult,
    old_line_count: int,
    new_line_count: int,
    *,
    allow_consolidation: bool = False,
    old_lines: list[str] | None = None,
    new_lines: list[str] | None = None
) -> None:
    """Raise ``ValueError`` if a result violates the public interface."""
    if not isinstance(result, tuple) or len(result) != 3:
        raise ValueError("A diff engine must return (mapping, unmatched_old, unmatched_new)")

    mapping, unmatched_old, unmatched_new = result
    if not isinstance(mapping, dict):
        raise ValueError("The line mapping must be a dictionary")
    if not isinstance(unmatched_old, list) or not isinstance(unmatched_new, list):
        raise ValueError("Unmatched line collections must be lists")

    old_values = list(mapping)
    new_values = list(mapping.values())
    if any(type(line) is not int or line < 1 or line > old_line_count for line in old_values):
        raise ValueError("Mapped old line numbers must be valid one-based line numbers")
    if any(type(line) is not int or line < 1 or line > new_line_count for line in new_values):
        raise ValueError("Mapped new line numbers must be valid one-based line numbers")
    if len(set(new_values)) != len(new_values):
        raise ValueError("A new line may be mapped at most once")

    for lines, limit, label in (
        (unmatched_old, old_line_count, "old"),
        (unmatched_new, new_line_count, "new"),
    ):
        if any(type(line) is not int or line < 1 or line > limit for line in lines):
            raise ValueError(f"Unmatched {label} line numbers must be valid one-based line numbers")
        if len(set(new_values)) != len(new_values):
            if not allow_consolidation:
                raise ValueError("A new line may be mapped at most once")

            if old_lines is None or new_lines is None:
                raise ValueError(
                    "Source lines are required to validate consolidations"
                )

            validate_consolidations(mapping, old_lines, new_lines)

    if set(old_values) & set(unmatched_old):
        raise ValueError("An old line cannot be both matched and unmatched")
    if set(new_values) & set(unmatched_new):
        raise ValueError("A new line cannot be both matched and unmatched")
    if set(old_values) | set(unmatched_old) != set(range(1, old_line_count + 1)):
        raise ValueError("Every old line must be either matched or unmatched")
    if set(new_values) | set(unmatched_new) != set(range(1, new_line_count + 1)):
        raise ValueError("Every new line must be either matched or unmatched")


class CustomDiffEngine:
    """Starting point for the project's future custom algorithm.

    Implement ``diff`` here, or create a separate class with the same method.
    The benchmark runner accepts any object implementing :class:`DiffEngine`.
    Keep predictions independent of dataset ground truth.
    """

    def diff(self, old_lines: list[str], new_lines: list[str]) -> DiffResult:
        """Return one-to-one exact matches and unresolved line numbers."""
        raise NotImplementedError("Implement the custom diff algorithm here")
