"""Language-independent token-level Git judges with source-line projection.

This is the project's own token diff and projection technique. It is not a
direct reproduction of CodeMapper's word-level processing.
"""

from __future__ import annotations

import math
from collections import Counter

from .diff_engine import DiffResult, complete_result
from .git_diff import DIFF_ALGORITHMS, git_diff
from .tokenization import tokenize_line, tokenize_lines

__all__ = ["GitTokenJudge", "token_judges", "tokenize_line", "tokenize_lines"]


class GitTokenJudge:
    """Run one Git algorithm over flattened tokens and project votes to lines."""

    def __init__(
        self,
        algorithm: str,
        minimum_score: float = 0.45,
        ambiguity_margin: float = 0.12,
    ) -> None:
        if algorithm not in DIFF_ALGORITHMS:
            raise ValueError(f"Unsupported Git diff algorithm {algorithm!r}")
        self.algorithm = algorithm
        self.name = f"{algorithm.title()}-Token"
        self.minimum_score = minimum_score
        self.ambiguity_margin = ambiguity_margin

    def predict(self, old_lines: list[str], new_lines: list[str]) -> dict[int, int]:
        old_tokens = tokenize_lines(old_lines)
        new_tokens = tokenize_lines(new_lines)
        if not old_tokens or not new_tokens:
            return {}

        token_diff = git_diff(
            [token for token, _ in old_tokens],
            [token for token, _ in new_tokens],
            self.algorithm,
        )
        old_token_counts = Counter(line for _, line in old_tokens)
        new_token_counts = Counter(line for _, line in new_tokens)
        matched_counts: Counter[tuple[int, int]] = Counter()
        for old_token_number, new_token_number in token_diff.mapping.items():
            old_line = old_tokens[old_token_number - 1][1]
            new_line = new_tokens[new_token_number - 1][1]
            matched_counts[(old_line, new_line)] += 1

        scores: dict[tuple[int, int], float] = {}
        for (old_line, new_line), count in matched_counts.items():
            old_size = old_token_counts[old_line]
            new_size = new_token_counts[new_line]
            score = count / math.sqrt(old_size * new_size)
            # Ignore a single coincidental token; a single-token line is only
            # sufficient when it was an exact token match on both sides.
            if count < 2 and not (old_size == new_size == count == 1):
                continue
            if score >= self.minimum_score:
                scores[(old_line, new_line)] = score

        def best_candidate(candidates: list[tuple[int, float]]) -> int | None:
            if not candidates:
                return None
            candidates.sort(key=lambda item: (-item[1], item[0]))
            if len(candidates) > 1 and candidates[0][1] - candidates[1][1] < self.ambiguity_margin:
                return None
            return candidates[0][0]

        old_best: dict[int, int] = {}
        for old_line in old_token_counts:
            best = best_candidate(
                [
                    (new_line, score)
                    for (candidate_old, new_line), score in scores.items()
                    if candidate_old == old_line
                ]
            )
            if best is not None:
                old_best[old_line] = best

        new_best: dict[int, int] = {}
        for new_line in new_token_counts:
            best = best_candidate(
                [
                    (old_line, score)
                    for (old_line, candidate_new), score in scores.items()
                    if candidate_new == new_line
                ]
            )
            if best is not None:
                new_best[new_line] = best

        return {
            old_line: new_line
            for old_line, new_line in old_best.items()
            if new_best.get(new_line) == old_line
        }

    def diff(self, old_lines: list[str], new_lines: list[str]) -> DiffResult:
        mapping = self.predict(old_lines, new_lines)
        return complete_result(mapping, old_lines, new_lines)


def token_judges() -> list[GitTokenJudge]:
    """Create token judges in stable display order."""
    return [GitTokenJudge(algorithm) for algorithm in DIFF_ALGORITHMS]
