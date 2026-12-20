"""Composable ensemble engine combining line and token diff judges."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence, Union

from .diff_engine import DiffResult, complete_result, validate_result
from .line_judges import GitLineJudge, line_judges
from .token_judges import GitTokenJudge, token_judges
from .voting import VotingResult, aggregate_votes, strict_majority_threshold

Judge = Union[GitLineJudge, GitTokenJudge]
MovementHook = Callable[[list[str], list[str], dict[int, int]], dict[int, int]]


def collect_predictions(
    old_lines: list[str],
    new_lines: list[str],
    judges: Sequence[Judge],
    movement_detector: MovementHook | None,
) -> dict[str, dict[int, int]]:
    """Validate each judge before and after optional movement recovery."""
    predictions: dict[str, dict[int, int]] = {}
    for judge in judges:
        result = judge.diff(old_lines, new_lines)
        validate_result(result, len(old_lines), len(new_lines))
        mapping = dict(result[0])
        if movement_detector is not None:
            mapping = movement_detector(old_lines, new_lines, mapping)
            validate_result(
                complete_result(mapping, old_lines, new_lines), len(old_lines), len(new_lines)
            )
        predictions[judge.name] = mapping

    return predictions


@dataclass(frozen=True)
class EnsembleReport:
    """Detailed per-judge and aggregate predictions for a single comparison."""

    judge_predictions: dict[str, dict[int, int]]
    voting: VotingResult


class EnsembleDiffEngine:
    """Vote over interchangeable judges; default to the full eight-judge set."""

    def __init__(
        self,
        judges: Sequence[Judge] | None = None,
        threshold: int | None = None,
        movement_detector: MovementHook | None = None,
    ) -> None:
        self.judges = list(judges) if judges is not None else line_judges() + token_judges()
        names = [judge.name for judge in self.judges]
        if not names or len(names) != len(set(names)):
            raise ValueError("An ensemble needs uniquely named judges")
        if threshold is not None and not 1 <= threshold <= len(self.judges):
            raise ValueError("threshold must be between one and the number of judges")
        self.threshold = (
            threshold if threshold is not None else strict_majority_threshold(len(self.judges))
        )
        self.movement_detector = movement_detector

    def analyze(self, old_lines: list[str], new_lines: list[str]) -> EnsembleReport:
        """Run each judge independently, optionally postprocess, then vote."""
        predictions = collect_predictions(old_lines, new_lines, self.judges, self.movement_detector)
        voting = aggregate_votes(predictions, len(old_lines), self.threshold)
        return EnsembleReport(predictions, voting)

    def diff(self, old_lines: list[str], new_lines: list[str]) -> DiffResult:
        report = self.analyze(old_lines, new_lines)
        mapping = report.voting.mapping
        return complete_result(mapping, old_lines, new_lines)


def four_line_judge_ensemble(threshold: int | None = None) -> EnsembleDiffEngine:
    """Return the four line-only judges; default majority is three votes."""
    return EnsembleDiffEngine(line_judges(), threshold)


def four_token_judge_ensemble(threshold: int | None = None) -> EnsembleDiffEngine:
    """Return the four token-only judges; default majority is three votes."""
    return EnsembleDiffEngine(token_judges(), threshold)


def full_ensemble_with_movement(threshold: int | None = None) -> EnsembleDiffEngine:
    """Return all eight judges with shared exact-move recovery enabled."""
    from .movement import detect_moved_lines

    return EnsembleDiffEngine(threshold=threshold, movement_detector=detect_moved_lines)
