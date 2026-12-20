"""Evaluation and benchmarking for interchangeable exact-line diff engines."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from enum import Enum
from time import perf_counter

from .dataset_loader import DatasetPair, GroundTruthMapping
from .diff_engine import DiffEngine, DiffResult, validate_engine_result
from .normalize import normalize_file


class EvaluationMode(str, Enum):
    """How unresolved lines are treated during scoring."""

    PARTIAL = "partial"
    STANDALONE = "standalone"


@dataclass(frozen=True)
class MappingError:
    """A ground-truth row that did not match the engine's prediction."""

    old_line: int
    old_content: str
    expected_new_line: int
    expected_new_content: str
    predicted_new_line: int
    predicted_new_content: str


@dataclass(frozen=True)
class EvaluationResult:
    """Metrics for one file pair or an aggregate of multiple pairs."""

    name: str
    total_ground_truth_mappings: int
    correct_mappings: int
    incorrect_mappings: int
    missing_predictions: int
    mapping_accuracy: float
    precision: float
    coverage: float
    execution_time_seconds: float
    unmatched_old_lines: int
    unmatched_new_lines: int
    errors: tuple[MappingError, ...] = ()


def evaluate_pair(
    engine: DiffEngine,
    pair: DatasetPair,
    mode: EvaluationMode = EvaluationMode.PARTIAL,
    detailed: bool = False,
) -> EvaluationResult:
    """Run one engine on a pair, then compare predictions with its annotations.

    Source lines are normalized through ``normalize_file`` before being sent to
    the algorithm. Ground truth is read only after the engine has run.
    """
    old_lines = normalize_file(str(pair.old_file))
    new_lines = normalize_file(str(pair.new_file))
    old_source = pair.old_file.read_text(encoding="utf-8").splitlines()
    new_source = pair.new_file.read_text(encoding="utf-8").splitlines()

    started = perf_counter()
    result: DiffResult = engine.diff(old_lines, new_lines)
    elapsed = perf_counter() - started
    validate_engine_result(engine, result, old_lines, new_lines)
    mapping, unmatched_old_list, unmatched_new_list = result
    unmatched_old = set(unmatched_old_list)
    unmatched_new = set(unmatched_new_list)

    expected: set[GroundTruthMapping] = set(pair.ground_truth)
    predicted: set[GroundTruthMapping] = set(mapping.items())
    if mode is EvaluationMode.STANDALONE:
        predicted.update((line, -1) for line in unmatched_old)
        predicted.update((-1, line) for line in unmatched_new)
        scored_expected = expected
    else:
        scored_expected = {(old, new) for old, new in expected if old > 0 and new > 0}
        predicted = {(old, new) for old, new in predicted if old > 0 and new > 0}

    correct_pairs = predicted & scored_expected
    incorrect_pairs = predicted - scored_expected
    missing_pairs = scored_expected - predicted
    denominator = len(scored_expected)
    accuracy = len(correct_pairs) / denominator if denominator else 1.0
    precision = (
        len(correct_pairs) / len(predicted) if predicted else (1.0 if not scored_expected else 0.0)
    )
    coverage = len(correct_pairs) / denominator if denominator else 1.0

    errors: list[MappingError] = []
    if detailed:
        reported_old_lines: set[int] = set()
        for old_line, expected_new_line in pair.ground_truth:
            if mode is EvaluationMode.PARTIAL and (old_line == -1 or expected_new_line == -1):
                continue
            if (old_line, expected_new_line) in predicted:
                continue
            if old_line > 0:
                reported_old_lines.add(old_line)
            old_content = old_source[old_line - 1] if old_line > 0 else ""
            expected_content = new_source[expected_new_line - 1] if expected_new_line > 0 else ""
            predicted_new_line = (
                mapping.get(old_line, -1)
                if old_line > 0
                else (expected_new_line if (-1, expected_new_line) in predicted else -1)
            )
            predicted_content = new_source[predicted_new_line - 1] if predicted_new_line > 0 else ""
            errors.append(
                MappingError(
                    old_line,
                    old_content,
                    expected_new_line,
                    expected_content,
                    predicted_new_line,
                    predicted_content,
                )
            )

        for old_line, predicted_new_line in incorrect_pairs:
            if old_line > 0 and old_line in reported_old_lines:
                continue
            expected_new_line = (
                next((new for old, new in pair.ground_truth if old == old_line), -1)
                if old_line > 0
                else -1
            )
            errors.append(
                MappingError(
                    old_line,
                    old_source[old_line - 1] if old_line > 0 else "",
                    expected_new_line,
                    new_source[expected_new_line - 1] if expected_new_line > 0 else "",
                    predicted_new_line,
                    new_source[predicted_new_line - 1] if predicted_new_line > 0 else "",
                )
            )

    return EvaluationResult(
        name=pair.name,
        total_ground_truth_mappings=len(pair.ground_truth),
        correct_mappings=len(correct_pairs),
        incorrect_mappings=len(incorrect_pairs),
        missing_predictions=len(missing_pairs),
        mapping_accuracy=accuracy,
        precision=precision,
        coverage=coverage,
        execution_time_seconds=elapsed,
        unmatched_old_lines=len(unmatched_old),
        unmatched_new_lines=len(unmatched_new),
        errors=tuple(errors),
    )


def aggregate_results(results: Iterable[EvaluationResult], name: str = "TOTAL") -> EvaluationResult:
    """Aggregate counts and timing; calculate rates from aggregate totals."""
    rows = list(results)
    total_gt = sum(row.total_ground_truth_mappings for row in rows)
    correct = sum(row.correct_mappings for row in rows)
    incorrect = sum(row.incorrect_mappings for row in rows)
    missing = sum(row.missing_predictions for row in rows)
    # In partial mode, total_gt may include explicit deletions not scored here.
    scored_total = correct + missing
    accuracy = correct / scored_total if scored_total else 1.0
    precision = (
        correct / (correct + incorrect)
        if correct + incorrect
        else (1.0 if not scored_total else 0.0)
    )
    coverage = correct / scored_total if scored_total else 1.0
    return EvaluationResult(
        name=name,
        total_ground_truth_mappings=total_gt,
        correct_mappings=correct,
        incorrect_mappings=incorrect,
        missing_predictions=missing,
        mapping_accuracy=accuracy,
        precision=precision,
        coverage=coverage,
        execution_time_seconds=sum(row.execution_time_seconds for row in rows),
        unmatched_old_lines=sum(row.unmatched_old_lines for row in rows),
        unmatched_new_lines=sum(row.unmatched_new_lines for row in rows),
        errors=tuple(error for row in rows for error in row.errors),
    )
