"""Command-line dataset benchmark for any :class:`DiffEngine` implementation.

Examples from the repository root::

    python -m src.main.benchmark
    python -m src.main.benchmark --mode standalone --detailed
    python -m src.main.benchmark --engine my_package.diff:MyEngine
"""

from __future__ import annotations

import argparse
import importlib
from pathlib import Path

from .baseline_diff import BaselineDiffEngine
from .dataset_loader import DatasetPair, load_dataset
from .diff_engine import DiffEngine
from .evaluation import EvaluationMode, EvaluationResult, aggregate_results, evaluate_pair


def _make_engine(specification: str) -> DiffEngine:
    if specification == "baseline":
        return BaselineDiffEngine()
    if ":" not in specification:
        raise ValueError("Custom engines must be specified as module.path:ClassName")
    module_name, class_name = specification.split(":", maxsplit=1)
    engine_type = getattr(importlib.import_module(module_name), class_name)
    return engine_type()


def _format_row(result: EvaluationResult) -> str:
    return (
        f"{result.name:<24} {result.total_ground_truth_mappings:>5} "
        f"{result.correct_mappings:>7} {result.incorrect_mappings:>9} "
        f"{result.missing_predictions:>7} {result.mapping_accuracy:>9.2%} "
        f"{result.precision:>9.2%} {result.coverage:>9.2%} "
        f"{result.execution_time_seconds * 1000:>10.3f} "
        f"{result.unmatched_old_lines:>12} {result.unmatched_new_lines:>12}"
    )


def print_report(results: list[EvaluationResult], mode: EvaluationMode) -> None:
    header = (
        f"{'Dataset':<24} {'GT':>5} {'Correct':>7} {'Incorrect':>9} {'Missing':>7} "
        f"{'Accuracy':>9} {'Precision':>9} {'Coverage':>9} {'Time ms':>10} "
        f"{'Old unmatched':>12} {'New unmatched':>12}"
    )
    print(f"Evaluation mode: {mode.value}")
    print(header)
    print("-" * len(header))
    for result in results:
        print(_format_row(result))
    print(_format_row(aggregate_results(results)))

    errors = [(result.name, error) for result in results for error in result.errors]
    if errors:
        print("\nDetailed mismatches (line contents are original source text):")
        for name, error in errors:
            print(
                f"{name}: old {error.old_line}: {error.old_content!r}; "
                f"expected new {error.expected_new_line}: {error.expected_new_content!r}; "
                f"predicted new {error.predicted_new_line}: {error.predicted_new_content!r}"
            )


def run_benchmark(
    engine: DiffEngine,
    pairs: list[DatasetPair],
    mode: EvaluationMode = EvaluationMode.PARTIAL,
    detailed: bool = False,
) -> list[EvaluationResult]:
    """Evaluate one engine against each pair; annotations never enter the engine."""
    return [evaluate_pair(engine, pair, mode, detailed) for pair in pairs]


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark source-code line diff engines")
    parser.add_argument(
        "--mappings-dir",
        type=Path,
        default=Path("dataset/mappings"),
        help="directory containing XML mapping files (default: dataset/mappings)",
    )
    parser.add_argument(
        "--engine",
        default="baseline",
        help="baseline or an import path in module.path:ClassName form",
    )
    parser.add_argument(
        "--mode",
        choices=[item.value for item in EvaluationMode],
        default=EvaluationMode.PARTIAL.value,
        help="partial correspondence scoring or standalone unmatched-as--1 scoring",
    )
    parser.add_argument(
        "--detailed", action="store_true", help="include line-level mismatch details"
    )
    args = parser.parse_args()

    engine = _make_engine(args.engine)
    pairs = load_dataset(args.mappings_dir)
    results = run_benchmark(engine, pairs, EvaluationMode(args.mode), args.detailed)
    print_report(results, EvaluationMode(args.mode))


if __name__ == "__main__":
    main()
