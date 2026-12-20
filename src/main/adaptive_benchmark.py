"""Comparative evaluation for adaptive, static, majority, and oracle voting."""

from __future__ import annotations

import argparse
import json
import statistics
from collections.abc import Mapping, Sequence
from pathlib import Path
from time import perf_counter
from typing import Any

from .adaptive_voting import adaptive_weighted_vote
from .baseline_diff import BaselineDiffEngine
from .benchmark_cases import (
    BenchmarkCase,
    cases_from_dataset,
    cases_from_synthetic,
    load_heldout_synthetic_cases,
)
from .benchmark_metrics import (
    BenchmarkRow,
    CaseMeasurement,
    _aggregate_counts,
    _make_row,
    _measure_mapping,
    render_markdown,
)
from .dataset_loader import load_dataset
from .features import FEATURE_NAMES, JUDGE_NAMES, CandidateFeatureExtractor
from .git_diff import DIFF_ALGORITHMS
from .model_store import correct_class_probability, load_reliability_bundle
from .movement import detect_moved_lines
from .reliability_data import default_judges
from .voting import aggregate_votes

__all__ = [
    "METHOD_ORDER",
    "BenchmarkCase",
    "BenchmarkRow",
    "CaseMeasurement",
    "benchmark_cases",
    "cases_from_dataset",
    "cases_from_synthetic",
    "load_heldout_synthetic_cases",
    "main",
    "render_markdown",
]


METHOD_ORDER = (
    "Python difflib baseline",
    *[f"{algorithm.title()}-Line" for algorithm in DIFF_ALGORITHMS],
    *[f"{algorithm.title()}-Token" for algorithm in DIFF_ALGORITHMS],
    "Strict majority (8)",
    "Equal active-voter weight",
    "Static training-accuracy weight",
    "ML per-line adaptive weight",
    "Candidate oracle upper bound",
)


def benchmark_cases(
    cases: Sequence[BenchmarkCase],
    bundle: Mapping[str, Any],
    repeats: int = 3,
    use_movement: bool = True,
) -> list[BenchmarkRow]:
    """Run all strategies with common judge predictions on each comparison."""
    if repeats < 1:
        raise ValueError("repeats must be at least one")
    if tuple(bundle.get("judge_names", ())) != JUDGE_NAMES:
        raise ValueError("Model bundle judge order does not match the benchmark")
    cases_by_split: dict[str, list[BenchmarkCase]] = {}
    for case in cases:
        cases_by_split.setdefault(case.split, []).append(case)

    repeated: dict[tuple[str, str], list[list[CaseMeasurement]]] = {}
    for split_name, split_cases in cases_by_split.items():
        for method in METHOD_ORDER:
            repeated[(split_name, method)] = []
        for _ in range(repeats):
            per_method: dict[str, list[CaseMeasurement]] = {method: [] for method in METHOD_ORDER}
            for case in split_cases:
                measurements = _evaluate_case(case, bundle, use_movement)
                for method, measurement in measurements.items():
                    per_method[method].append(measurement)
            for method, values in per_method.items():
                repeated[(split_name, method)].append(values)

    rows: list[BenchmarkRow] = []
    for split_name in cases_by_split:
        for method in METHOD_ORDER:
            runs = repeated[(split_name, method)]
            first = runs[0]
            totals = _aggregate_counts(first)
            timing_totals = [sum(result.runtime_seconds for result in run) for run in runs]
            overhead_totals = [
                sum(result.ml_inference_overhead_seconds for result in run) for run in runs
            ]
            rows.append(
                _make_row(
                    split_name,
                    method,
                    totals,
                    statistics.median(timing_totals),
                    statistics.median(overhead_totals),
                )
            )
    return rows


def _evaluate_case(
    case: BenchmarkCase,
    bundle: Mapping[str, Any],
    use_movement: bool,
) -> dict[str, CaseMeasurement]:
    old_lines = list(case.old_lines)
    new_lines = list(case.new_lines)
    timings: dict[str, float] = {}
    predictions: dict[str, dict[int, int]] = {}
    judges = default_judges()
    for judge in judges:
        started = perf_counter()
        result = judge.diff(old_lines, new_lines)
        mapping = dict(result[0])
        if use_movement:
            mapping = detect_moved_lines(old_lines, new_lines, mapping)
        timings[judge.name] = perf_counter() - started
        predictions[judge.name] = mapping

    started = perf_counter()
    baseline = BaselineDiffEngine().diff(old_lines, new_lines)[0]
    baseline_time = perf_counter() - started

    methods: dict[str, tuple[dict[int, int], float, float]] = {}
    methods["Python difflib baseline"] = (baseline, baseline_time, 0.0)
    for judge_name in JUDGE_NAMES:
        methods[judge_name] = (predictions[judge_name], timings[judge_name], 0.0)

    all_judge_time = sum(timings.values())
    started = perf_counter()
    majority = aggregate_votes(predictions, len(old_lines), threshold=5)
    majority_vote_time = perf_counter() - started
    methods["Strict majority (8)"] = (majority.mapping, all_judge_time + majority_vote_time, 0.0)

    equal_weights = {
        name: {old_line: 1.0 for old_line in mappings} for name, mappings in predictions.items()
    }
    started = perf_counter()
    equal_active = adaptive_weighted_vote(
        predictions,
        equal_weights,
        len(old_lines),
        threshold_share=0.5,
        minimum_candidate_weight=float(bundle.get("minimum_candidate_weight", 0.5)),
    )
    equal_time = perf_counter() - started
    methods["Equal active-voter weight"] = (equal_active.mapping, all_judge_time + equal_time, 0.0)

    static_weights = _static_training_weights(bundle)
    per_line_static = {
        name: {old_line: static_weights[name] for old_line in mappings}
        for name, mappings in predictions.items()
    }
    started = perf_counter()
    static = adaptive_weighted_vote(
        predictions,
        per_line_static,
        len(old_lines),
        threshold_share=0.5,
        minimum_candidate_weight=float(bundle.get("minimum_candidate_weight", 0.5)),
    )
    static_time = perf_counter() - started
    methods["Static training-accuracy weight"] = (static.mapping, all_judge_time + static_time, 0.0)

    ml_started = perf_counter()
    feature_extractor = CandidateFeatureExtractor(old_lines, new_lines, predictions)
    features = feature_extractor.extract_all()
    ml_weights: dict[str, dict[int, float]] = {name: {} for name in JUDGE_NAMES}
    for judge_name in JUDGE_NAMES:
        for old_line, feature_dict in features[judge_name].items():
            vector = [float(feature_dict[name]) for name in FEATURE_NAMES]
            ml_weights[judge_name][old_line] = correct_class_probability(
                bundle["models"][judge_name], vector
            )
    ml = adaptive_weighted_vote(
        predictions,
        ml_weights,
        len(old_lines),
        threshold_share=0.5,
        minimum_candidate_weight=float(bundle.get("minimum_candidate_weight", 0.5)),
    )
    ml_overhead = perf_counter() - ml_started
    methods["ML per-line adaptive weight"] = (ml.mapping, all_judge_time + ml_overhead, ml_overhead)

    oracle_started = perf_counter()
    candidate_oracle = {
        old_line: expected_new
        for old_line, expected_new in case.ground_truth.items()
        if expected_new > 0
        and any(
            old_line in mapping and mapping[old_line] == expected_new
            for mapping in predictions.values()
        )
    }
    oracle_time = perf_counter() - oracle_started
    methods["Candidate oracle upper bound"] = (candidate_oracle, all_judge_time + oracle_time, 0.0)

    candidate_hit_lines = {
        old_line
        for old_line, expected_new in case.ground_truth.items()
        if expected_new > 0
        and any(mapping.get(old_line) == expected_new for mapping in predictions.values())
    }
    output: dict[str, CaseMeasurement] = {}
    for method, (mapping, runtime, ml_overhead_seconds) in methods.items():
        output[method] = _measure_mapping(
            case,
            method,
            mapping,
            candidate_hit_lines,
            runtime,
            ml_overhead_seconds,
        )
    return output


def _static_training_weights(bundle: Mapping[str, Any]) -> dict[str, float]:
    weights = {}
    metrics = bundle.get("validation_metrics", {})
    for judge_name in JUDGE_NAMES:
        distribution = metrics.get(judge_name, {}).get("class_distribution", {})
        correct = distribution.get("correct", 0)
        total = correct + distribution.get("incorrect", 0)
        weights[judge_name] = correct / total if total else 0.0
    return weights


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Benchmark adaptive voting against voting baselines"
    )
    parser.add_argument(
        "--model", type=Path, required=True, help="explicit path to a trusted reliability artifact"
    )
    parser.add_argument("--mappings-dir", type=Path, default=Path("dataset/mappings"))
    parser.add_argument(
        "--synthetic-config", type=Path, default=Path("results/synthetic_generation.json")
    )
    parser.add_argument(
        "--training-metrics", type=Path, default=Path("results/reliability_training_metrics.json")
    )
    parser.add_argument("--instructor-mappings-dir", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=Path("results/adaptive_benchmark.md"))
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--no-movement", action="store_true")
    args = parser.parse_args(argv)

    bundle = load_reliability_bundle(args.model, trusted=True)
    cases = load_heldout_synthetic_cases(args.synthetic_config)
    group_pairs = load_dataset(args.mappings_dir)
    cases.extend(cases_from_dataset(group_pairs, "Group XML dataset"))
    if args.instructor_mappings_dir is not None:
        if args.instructor_mappings_dir.is_dir():
            cases.extend(
                cases_from_dataset(load_dataset(args.instructor_mappings_dir), "Instructor dataset")
            )
        else:
            print(f"Instructor dataset unavailable; skipped: {args.instructor_mappings_dir}")

    rows = benchmark_cases(cases, bundle, args.repeats, use_movement=not args.no_movement)
    training_metrics = None
    if args.training_metrics.is_file():
        training_metrics = json.loads(args.training_metrics.read_text(encoding="utf-8"))
    report = render_markdown(rows, args.repeats, training_metrics)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(report, encoding="utf-8")
    print(report, end="")
    print(f"Saved adaptive benchmark to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
