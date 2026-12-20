"""Measure adaptive voting results and render a comparison report."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from .benchmark_cases import BenchmarkCase


@dataclass(frozen=True)
class CaseMeasurement:
    """Metrics and runtime for one method on one pair."""

    method: str
    correct: int
    incorrect: int
    missing: int
    evaluated_mappings: int
    accepted: int
    unresolved_old: int
    candidate_hits: int
    deletions: int
    unresolved_deleted: int
    runtime_seconds: float
    ml_inference_overhead_seconds: float
    category_counts: Mapping[str, tuple[int, int, int]]


@dataclass(frozen=True)
class BenchmarkRow:
    """Aggregate metrics for one strategy on one dataset split."""

    split: str
    method: str
    evaluated_mappings: int
    correct: int
    incorrect: int
    accuracy: float
    accepted: int
    precision: float
    coverage: float
    unresolved_old: int
    false_deletion_predictions: int
    candidate_recall: float
    runtime_median_seconds: float
    ml_inference_overhead_seconds: float
    deletions: int
    unresolved_deleted: int
    category_metrics: Mapping[str, Mapping[str, float | int]]


def _measure_mapping(
    case: BenchmarkCase,
    method: str,
    mapping: Mapping[int, int],
    candidate_hit_lines: set[int],
    runtime: float,
    ml_overhead: float,
) -> CaseMeasurement:
    positive_truth = {old: new for old, new in case.ground_truth.items() if old > 0 and new > 0}
    correct = sum(mapping.get(old) == new for old, new in positive_truth.items())
    incorrect = sum(
        1 for old, new in mapping.items() if old not in positive_truth or positive_truth[old] != new
    )
    missing = len(positive_truth) - correct
    categories: dict[str, tuple[int, int, int]] = {}
    category_names = {
        category
        for old, labels in case.categories_by_old_line.items()
        if old in positive_truth
        for category in labels
    }
    for category in category_names:
        old_lines = {
            old
            for old, labels in case.categories_by_old_line.items()
            if category in labels and old in positive_truth
        }
        total = len(old_lines)
        category_correct = sum(mapping.get(old) == positive_truth[old] for old in old_lines)
        category_incorrect = sum(
            old in mapping and mapping[old] != positive_truth[old] for old in old_lines
        )
        categories[category] = (total, category_correct, category_incorrect)
    return CaseMeasurement(
        method,
        int(correct),
        int(incorrect),
        int(missing),
        len(positive_truth),
        len(mapping),
        len(case.old_lines) - len(mapping),
        sum(old in candidate_hit_lines for old in positive_truth),
        sum(new == -1 for new in case.ground_truth.values()),
        sum(new == -1 and old not in mapping for old, new in case.ground_truth.items()),
        runtime,
        ml_overhead,
        categories,
    )


def _aggregate_counts(measurements: Sequence[CaseMeasurement]) -> dict[str, Any]:
    fields = (
        "correct",
        "incorrect",
        "missing",
        "evaluated_mappings",
        "accepted",
        "unresolved_old",
        "candidate_hits",
        "deletions",
        "unresolved_deleted",
    )
    totals = {
        field: sum(getattr(measurement, field) for measurement in measurements) for field in fields
    }
    category_counts: dict[str, list[int]] = {}
    for measurement in measurements:
        for category, counts in measurement.category_counts.items():
            bucket = category_counts.setdefault(category, [0, 0, 0])
            for index, value in enumerate(counts):
                bucket[index] += value
    totals["category_counts"] = category_counts
    return totals


def _make_row(
    split_name: str,
    method: str,
    totals: Mapping[str, Any],
    runtime_seconds: float,
    ml_overhead_seconds: float,
) -> BenchmarkRow:
    correct = totals["correct"]
    incorrect = totals["incorrect"]
    evaluated = totals["evaluated_mappings"]
    accepted = totals["accepted"]
    precision = correct / accepted if accepted else 0.0
    accuracy = correct / evaluated if evaluated else 1.0
    coverage = correct / evaluated if evaluated else 1.0
    candidate_recall = totals["candidate_hits"] / evaluated if evaluated else 1.0
    category_metrics: dict[str, dict[str, float | int]] = {}
    for category, (count, category_correct, category_incorrect) in totals[
        "category_counts"
    ].items():
        category_metrics[category] = {
            "evaluated": count,
            "correct": category_correct,
            "incorrect": category_incorrect,
            "accuracy": category_correct / count if count else 1.0,
        }
    return BenchmarkRow(
        split_name,
        method,
        evaluated,
        correct,
        incorrect,
        accuracy,
        accepted,
        precision,
        coverage,
        totals["unresolved_old"],
        0,  # Unmatched output is unresolved; no strategy asserts a deletion.
        candidate_recall,
        runtime_seconds,
        ml_overhead_seconds,
        totals["deletions"],
        totals["unresolved_deleted"],
        category_metrics,
    )


def render_markdown(
    rows: Sequence[BenchmarkRow], repeats: int, training_metrics: Mapping[str, Any] | None = None
) -> str:
    """Render aggregate results, category metrics, and model training evidence."""
    lines = [
        "# ML Adaptive Ensemble Comparative Evaluation",
        "",
        (
            f"Repeated runs: **{repeats}**. Runtimes are medians over repeated totals. "
            "Git subprocesses and movement processing are included; ML inference overhead is reported separately."
        ),
        "",
        (
            "A mapping is counted against positive old-to-new annotations. Deletions are reported separately. "
            "Unmatched lines are unresolved, not confirmed deletions; therefore false confirmed-deletion predictions are zero."
        ),
        "Candidate oracle is a per-old-line upper bound: it uses ground truth only to select among judge candidates and ignores global one-to-one conflicts.",
        "",
        "| Evaluation | Method | Evaluated | Correct | Incorrect | Accuracy | Accepted | Precision | Coverage | Unresolved old | False deletions | Candidate recall | Median ms | ML overhead ms | GT deletions | Deleted unresolved |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {row.split} | {row.method} | {row.evaluated_mappings} | {row.correct} | {row.incorrect} "
            f"| {row.accuracy:.2%} | {row.accepted} | {row.precision:.2%} | {row.coverage:.2%} "
            f"| {row.unresolved_old} | {row.false_deletion_predictions} | {row.candidate_recall:.2%} "
            f"| {row.runtime_median_seconds * 1000:.3f} | {row.ml_inference_overhead_seconds * 1000:.3f} "
            f"| {row.deletions} | {row.unresolved_deleted} |"
        )
    lines.extend(["", "## Synthetic performance by mutation category", ""])
    category_rows = [row for row in rows if row.category_metrics]
    if category_rows:
        lines.extend(
            [
                "| Evaluation | Method | Category | Lines | Correct | Incorrect | Accuracy |",
                "| --- | --- | --- | ---: | ---: | ---: | ---: |",
            ]
        )
        for row in category_rows:
            for category, metrics in sorted(row.category_metrics.items()):
                lines.append(
                    f"| {row.split} | {row.method} | {category} | {metrics['evaluated']} "
                    f"| {metrics['correct']} | {metrics['incorrect']} | {metrics['accuracy']:.2%} |"
                )
    else:
        lines.append("No synthetic category annotations were available.")

    if training_metrics is not None:
        lines.extend(["", "## Training and validation evidence", ""])
        lines.append(
            f"- Model-fit training time (sum over eight models): {training_metrics.get('aggregate_model_training_time_seconds', 0):.6f} seconds."
        )
        lines.append(
            f"- End-to-end training pipeline time: {training_metrics.get('total_pipeline_time_seconds', 0):.3f} seconds."
        )
        lines.append(
            f"- Validation-selected minimum candidate weight: {training_metrics.get('selected_minimum_candidate_weight', 'unknown')}."
        )
        lines.append("")
        lines.append(
            "| Judge | Train n | Incorrect | Correct | Validation accuracy | Precision | Recall | Brier | Depth |"
        )
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for judge_name, values in training_metrics.get("models", {}).items():
            distribution = values.get("class_distribution", {})
            lines.append(
                f"| {judge_name} | {values.get('training_examples', 0)} "
                f"| {distribution.get('incorrect', 0)} | {distribution.get('correct', 0)} "
                f"| {_format_percentage(values.get('validation_accuracy'))} "
                f"| {_format_percentage(values.get('validation_precision'))} "
                f"| {_format_percentage(values.get('validation_recall'))} "
                f"| {_format_number(values.get('validation_brier_score'))} "
                f"| {values.get('tree_depth', 0)} |"
            )
    return "\n".join(lines).rstrip() + "\n"


def _format_percentage(value: Any) -> str:
    return "n/a" if value is None else f"{float(value):.2%}"


def _format_number(value: Any) -> str:
    return "n/a" if value is None else f"{float(value):.4f}"
