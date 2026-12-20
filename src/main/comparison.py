"""Repeated comparative evaluation of the baseline and ensemble variants."""

from __future__ import annotations

import argparse
import statistics
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from .baseline_diff import BaselineDiffEngine
from .dataset_loader import DatasetPair, load_dataset
from .ensemble import (
    EnsembleDiffEngine,
    four_line_judge_ensemble,
    four_token_judge_ensemble,
    full_ensemble_with_movement,
)
from .evaluation import EvaluationMode, EvaluationResult, MappingError, evaluate_pair
from .line_judges import line_judges
from .token_judges import token_judges


@dataclass(frozen=True)
class ComparisonRow:
    """Aggregate metrics and errors for one engine over the supplied dataset."""

    name: str
    total_mappings: int
    correct_mappings: int
    incorrect_mappings: int
    missing_predictions: int
    accuracy: float
    precision: float
    coverage: float
    median_runtime_seconds: float
    accepted_mappings: int
    unresolved_mappings: int
    errors: tuple[tuple[str, MappingError], ...]


def engine_catalog() -> list[tuple[str, object]]:
    """Build the 13 requested variants in report order."""
    engines: list[tuple[str, object]] = [("Python difflib baseline", BaselineDiffEngine())]
    engines.extend((judge.name, judge) for judge in line_judges())
    engines.extend((judge.name, judge) for judge in token_judges())
    engines.extend(
        [
            ("Four-judge line ensemble", four_line_judge_ensemble()),
            ("Four-judge token ensemble", four_token_judge_ensemble()),
            ("Full eight-judge ensemble", EnsembleDiffEngine()),
            ("Full ensemble + movement", full_ensemble_with_movement()),
        ]
    )
    return engines


def compare_engine(
    name: str,
    engine,
    pairs: list[DatasetPair],
    repeats: int = 3,
) -> ComparisonRow:
    """Evaluate one engine repeatedly and use median total engine time.

    File reading and framework normalization happen before the timed engine
    invocation. For Git-backed judges, every Git subprocess and temporary-file
    operation is inside ``evaluate_pair``'s timed engine call.
    """
    if repeats < 1:
        raise ValueError("repeats must be at least one")

    repeated_results: list[list[EvaluationResult]] = []
    for _ in range(repeats):
        repeated_results.append(
            [evaluate_pair(engine, pair, EvaluationMode.PARTIAL, detailed=True) for pair in pairs]
        )

    first_results = repeated_results[0]
    total_mappings = sum(result.total_ground_truth_mappings for result in first_results)
    correct = sum(result.correct_mappings for result in first_results)
    incorrect = sum(result.incorrect_mappings for result in first_results)
    missing = sum(result.missing_predictions for result in first_results)
    scored_ground_truth = correct + missing
    accuracy = correct / scored_ground_truth if scored_ground_truth else 1.0
    precision = (
        correct / (correct + incorrect)
        if correct + incorrect
        else (1.0 if not scored_ground_truth else 0.0)
    )
    coverage = correct / scored_ground_truth if scored_ground_truth else 1.0
    runtimes = [
        sum(result.execution_time_seconds for result in pass_results)
        for pass_results in repeated_results
    ]
    accepted = sum(
        pair.old_line_count - result.unmatched_old_lines
        for pair, result in zip(pairs, first_results)
    )
    unresolved = sum(result.unmatched_old_lines for result in first_results)
    errors = tuple(
        (result.name, error)
        for result in first_results
        for error in result.errors
        if error.old_line > 0
        and error.predicted_new_line > 0
        and error.predicted_new_line != error.expected_new_line
    )
    return ComparisonRow(
        name,
        total_mappings,
        correct,
        incorrect,
        missing,
        accuracy,
        precision,
        coverage,
        statistics.median(runtimes),
        accepted,
        unresolved,
        errors,
    )


def compare_engines(
    pairs: list[DatasetPair],
    engines: Iterable[tuple[str, object]] | None = None,
    repeats: int = 3,
) -> list[ComparisonRow]:
    """Run each catalog engine against all dataset pairs."""
    catalog = list(engines if engines is not None else engine_catalog())
    return [compare_engine(name, engine, pairs, repeats) for name, engine in catalog]


def render_markdown(rows: list[ComparisonRow], repeats: int) -> str:
    """Render a readable metrics table and per-prediction error details."""
    lines = [
        "# Ensemble Diff Comparative Benchmark",
        "",
        (
            f"Repeated runs per engine: **{repeats}**. Runtime is the median total engine-call time "
            "across dataset pairs; Git process and temporary-file overhead are included."
        ),
        "",
        (
            "Partial correspondence scoring excludes ground-truth rows containing `-1` from the "
            "accuracy/coverage denominator. Unmatched old lines are unresolved, not confirmed deletions."
        ),
        "",
        "| Engine | GT rows | Correct | Incorrect | Missing | Accuracy | Precision | Coverage | Median ms | Accepted | Unresolved old |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {row.name} | {row.total_mappings} | {row.correct_mappings} | {row.incorrect_mappings} "
            f"| {row.missing_predictions} | {row.accuracy:.2%} | {row.precision:.2%} | {row.coverage:.2%} "
            f"| {row.median_runtime_seconds * 1000:.3f} | {row.accepted_mappings} | {row.unresolved_mappings} |"
        )

    lines.extend(["", "## Incorrect mapping details", ""])
    for row in rows:
        if not row.errors:
            continue
        lines.append(f"### {row.name}")
        lines.append("")
        for dataset_name, error in row.errors:
            lines.append(
                f"- {dataset_name}: old line {error.old_line} `{error.old_content}`; "
                f"expected new line {error.expected_new_line} `{error.expected_new_content}`; "
                f"predicted new line {error.predicted_new_line} `{error.predicted_new_content}`."
            )
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare diff algorithms on XML-mapped datasets")
    parser.add_argument("--mappings-dir", type=Path, default=Path("dataset/mappings"))
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path, default=Path("results/ensemble_benchmark.md"))
    args = parser.parse_args(argv)
    if args.repeats < 1:
        parser.error("--repeats must be at least one")

    pairs = load_dataset(args.mappings_dir)
    rows = compare_engines(pairs, repeats=args.repeats)
    report = render_markdown(rows, args.repeats)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(report, encoding="utf-8")
    print(report, end="")
    print(f"Saved benchmark report to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
