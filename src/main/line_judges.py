"""Line-level Git diff judges and conservative replacement pairing."""

from __future__ import annotations

from difflib import SequenceMatcher

from .diff_engine import DiffResult, complete_result
from .git_diff import DIFF_ALGORITHMS, git_diff
from .normalize import normalize_line


def _mutual_best_pairs(
    old_lines: list[str],
    new_lines: list[str],
    old_numbers: tuple[int, ...],
    new_numbers: tuple[int, ...],
    minimum_score: float,
    ambiguity_margin: float,
) -> dict[int, int]:
    """Pair only clear mutual best similarities in one replacement hunk."""
    if not old_numbers or not new_numbers:
        return {}

    scores: dict[tuple[int, int], float] = {}
    for old_number in old_numbers:
        old_text = old_lines[old_number - 1]
        for new_number in new_numbers:
            new_text = new_lines[new_number - 1]
            score = SequenceMatcher(None, old_text, new_text, autojunk=False).ratio()
            if score >= minimum_score:
                scores[(old_number, new_number)] = score

    def unique_best(candidates: list[tuple[int, float]]) -> int | None:
        if not candidates:
            return None
        candidates.sort(key=lambda item: (-item[1], item[0]))
        if len(candidates) > 1 and candidates[0][1] - candidates[1][1] < ambiguity_margin:
            return None
        return candidates[0][0]

    best_new: dict[int, int] = {}
    for old_number in old_numbers:
        best = unique_best(
            [
                (new_number, score)
                for (candidate_old, new_number), score in scores.items()
                if candidate_old == old_number
            ]
        )
        if best is not None:
            best_new[old_number] = best

    best_old: dict[int, int] = {}
    for new_number in new_numbers:
        best = unique_best(
            [
                (old_number, score)
                for (old_number, candidate_new), score in scores.items()
                if candidate_new == new_number
            ]
        )
        if best is not None:
            best_old[new_number] = best

    return {
        old_number: new_number
        for old_number, new_number in best_new.items()
        if best_old.get(new_number) == old_number
    }


class GitLineJudge:
    """One of the four line-level Git judges.

    All four judges use the shared parser and conservative mutual-best scoring
    to suggest correspondences inside changed regions. Movement recovery is a
    separate later postprocessing concern.
    """

    def __init__(
        self,
        algorithm: str,
        minimum_similarity: float = 0.35,
        ambiguity_margin: float = 0.08,
    ) -> None:
        if algorithm not in DIFF_ALGORITHMS:
            raise ValueError(f"Unsupported Git diff algorithm {algorithm!r}")
        self.algorithm = algorithm
        self.name = f"{algorithm.title()}-Line"
        self.minimum_similarity = minimum_similarity
        self.ambiguity_margin = ambiguity_margin

    def predict(self, old_lines: list[str], new_lines: list[str]) -> dict[int, int]:
        normalized_old = [normalize_line(line) for line in old_lines]
        normalized_new = [normalize_line(line) for line in new_lines]
        parsed = git_diff(normalized_old, normalized_new, self.algorithm)
        mapping = dict(parsed.mapping)

        for region in parsed.regions:
            old_remaining = tuple(number for number in region.old_lines if number not in mapping)
            already_used_new = set(mapping.values())
            new_remaining = tuple(
                number for number in region.new_lines if number not in already_used_new
            )
            mapping.update(
                _mutual_best_pairs(
                    normalized_old,
                    normalized_new,
                    old_remaining,
                    new_remaining,
                    self.minimum_similarity,
                    self.ambiguity_margin,
                )
            )
        return mapping

    def diff(self, old_lines: list[str], new_lines: list[str]) -> DiffResult:
        mapping = self.predict(old_lines, new_lines)
        return complete_result(mapping, old_lines, new_lines)


def line_judges() -> list[GitLineJudge]:
    """Create judges in stable display order."""
    return [GitLineJudge(algorithm) for algorithm in DIFF_ALGORITHMS]
