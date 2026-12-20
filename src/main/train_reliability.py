"""Train and persist one shallow judge-reliability model per diff judge.

Run from the repository root with ``python -m src.main.train_reliability``.
The script creates source-file-separated train/validation/test groups first,
uses only train and validation labels here, and persists the split manifest for
later held-out evaluation.
"""

from __future__ import annotations

import argparse
import json
import random
import sysconfig
from collections.abc import Mapping, Sequence
from pathlib import Path
from time import perf_counter
from typing import Any

from .features import FEATURE_NAMES, JUDGE_NAMES
from .model_store import (
    correct_class_probability,
    save_reliability_bundle,
)
from .model_training import DEFAULT_HYPERPARAMETERS, train_reliability_models
from .reliability_data import build_labeled_examples
from .synthetic_data import (
    MutationConfig,
    collect_source_files,
    generate_pairs,
    save_generation_config,
    split_corpus_files,
)

__all__ = [
    "DEFAULT_HYPERPARAMETERS",
    "main",
    "select_validation_weight_threshold",
    "train_from_corpus",
    "train_reliability_models",
]


def train_from_corpus(
    roots: Sequence[Path],
    extensions: Sequence[str],
    max_files: int,
    examples_per_file: int,
    max_lines: int,
    seed: int,
    hyperparameters: Mapping[str, Any],
    model_path: Path,
    metrics_path: Path,
    generation_config_path: Path,
    tune_hyperparameters: bool = True,
    exclude_roots: Sequence[Path] = (),
) -> dict[str, Any]:
    """Collect, file-split, generate, fit, validate, and persist the model."""
    pipeline_started = perf_counter()
    all_corpus_files = collect_source_files(
        roots or None,
        extensions=extensions,
        exclude_roots=exclude_roots,
    )
    corpus_files = sorted(
        random.Random(seed).sample(
            all_corpus_files,
            min(max_files, len(all_corpus_files)),
        )
    )
    if len(corpus_files) < 3:
        raise ValueError(
            f"Need at least three eligible source files for group splits; found {len(corpus_files)}"
        )
    source_splits = split_corpus_files(corpus_files, seed=seed)
    config = MutationConfig()
    save_generation_config(
        generation_config_path,
        corpus_files,
        source_splits,
        seed,
        config,
        examples_per_file,
        max_lines,
        exclude_roots=exclude_roots,
    )

    generated = generate_pairs(
        {"train": source_splits["train"], "validation": source_splits["validation"]},
        examples_per_file=examples_per_file,
        seed=seed,
        config=config,
        max_lines=max_lines,
    )
    training_examples = build_labeled_examples(generated["train"], use_movement=True)
    validation_examples = build_labeled_examples(generated["validation"], use_movement=True)

    corpus_config = {
        "source_roots": [str(path.resolve()) for path in roots],
        "extensions": list(extensions),
        "explicit_exclusion_roots": [str(path.resolve()) for path in exclude_roots],
        "eligible_source_files": len(all_corpus_files),
        "selected_source_files": len(corpus_files),
        "train_source_files": len(source_splits["train"]),
        "validation_source_files": len(source_splits["validation"]),
        "test_source_files_reserved": len(source_splits["test"]),
        "examples_per_file": examples_per_file,
        "max_lines_per_source": max_lines,
        "generation_config_path": str(generation_config_path),
        "test_split_not_generated_or_scored_during_training": True,
    }
    bundle, model_metrics = train_reliability_models(
        training_examples,
        validation_examples,
        hyperparameters=hyperparameters,
        random_seed=seed,
        training_corpus_config=corpus_config,
        tune_hyperparameters=tune_hyperparameters,
    )
    tuned_minimum_weight, threshold_validation_metrics = select_validation_weight_threshold(
        bundle["models"],
        generated["validation"],
    )
    bundle["minimum_candidate_weight"] = tuned_minimum_weight
    bundle["decision_threshold_selection"] = (
        "selected by validation F1; tie-break by precision then higher minimum weight"
    )
    bundle["validation_threshold_metrics"] = threshold_validation_metrics
    save_reliability_bundle(bundle, model_path)

    overall_training_time = sum(row["training_time_seconds"] for row in model_metrics.values())
    report = {
        "model_path": str(model_path),
        "generation_config_path": str(generation_config_path),
        "eligible_source_files": len(all_corpus_files),
        "selected_source_files": len(corpus_files),
        "generated_training_pairs": len(generated["train"]),
        "generated_validation_pairs": len(generated["validation"]),
        "training_rows": len(training_examples),
        "validation_rows": len(validation_examples),
        "aggregate_model_training_time_seconds": overall_training_time,
        "total_pipeline_time_seconds": perf_counter() - pipeline_started,
        "random_seed": seed,
        "selected_minimum_candidate_weight": tuned_minimum_weight,
        "validation_threshold_metrics": threshold_validation_metrics,
        "models": model_metrics,
    }
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def select_validation_weight_threshold(
    models: Mapping[str, Any],
    validation_pairs,
    candidates: Sequence[float] = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0),
) -> tuple[float, dict[str, float | int]]:
    """Select an absolute reliability-mass cutoff on held-out validation pairs.

    Predictions and feature vectors are built once. Labels are consulted only
    to choose a threshold; the held-out test file split is never passed here.
    """
    from .adaptive_voting import adaptive_weighted_vote
    from .features import CandidateFeatureExtractor
    from .reliability_data import default_judges, run_judge_predictions

    if not candidates or any(value < 0 for value in candidates):
        raise ValueError("threshold candidates must be a nonempty sequence of nonnegative weights")
    prepared = []
    for pair in validation_pairs:
        old_lines = pair.old_content()
        new_lines = pair.new_content()
        predictions = run_judge_predictions(
            old_lines, new_lines, default_judges(), use_movement=True
        )
        extractor = CandidateFeatureExtractor(old_lines, new_lines, predictions)
        reliabilities: dict[str, dict[int, float]] = {name: {} for name in JUDGE_NAMES}
        feature_rows = extractor.extract_all()
        for judge_name in JUDGE_NAMES:
            for old_line, feature_dict in feature_rows[judge_name].items():
                feature_vector = [float(feature_dict[name]) for name in FEATURE_NAMES]
                reliabilities[judge_name][old_line] = correct_class_probability(
                    models[judge_name],
                    feature_vector,
                )
        prepared.append((pair, predictions, reliabilities))

    best_threshold = float(candidates[0])
    best_metrics: dict[str, float | int] | None = None
    best_key: tuple[float, float, float] | None = None
    for candidate_threshold in sorted({float(value) for value in candidates}):
        correct = incorrect = positive_ground_truth = accepted = 0
        for pair, predictions, reliabilities in prepared:
            result = adaptive_weighted_vote(
                predictions,
                reliabilities,
                len(pair.old_lines),
                threshold_share=0.5,
                minimum_candidate_weight=candidate_threshold,
            )
            truth = pair.ground_truth
            positive_ground_truth += sum(new_line > 0 for new_line in truth.values())
            accepted += len(result.mapping)
            for old_line, new_line in result.mapping.items():
                if truth.get(old_line, -1) == new_line:
                    correct += 1
                else:
                    incorrect += 1
        missing = max(0, positive_ground_truth - correct)
        precision = correct / accepted if accepted else 0.0
        recall = correct / positive_ground_truth if positive_ground_truth else 1.0
        f1 = (2 * precision * recall / (precision + recall)) if precision + recall else 0.0
        metrics: dict[str, float | int] = {
            "validation_correct": correct,
            "validation_incorrect": incorrect,
            "validation_missing": missing,
            "validation_accepted": accepted,
            "validation_precision": precision,
            "validation_coverage": recall,
            "validation_f1": f1,
        }
        key = (f1, precision, candidate_threshold)
        if best_key is None or key > best_key:
            best_key = key
            best_threshold = candidate_threshold
            best_metrics = metrics
    return best_threshold, best_metrics or {}


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train one reliability model for each diff judge")
    parser.add_argument(
        "--corpus-root",
        type=Path,
        action="append",
        default=[],
        help="source root; repeat for multiple roots (default: Python standard library)",
    )
    parser.add_argument(
        "--exclude-root",
        type=Path,
        action="append",
        default=[],
        help="corpus subtree to exclude; repeat for manual/instructor evaluation data",
    )
    parser.add_argument(
        "--extensions", nargs="+", default=[".py"], help="source extensions to collect"
    )
    parser.add_argument(
        "--max-files", type=int, default=18, help="maximum deterministic corpus size"
    )
    parser.add_argument("--examples-per-file", type=int, default=2)
    parser.add_argument("--max-lines", type=int, default=60)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-depth", type=int, default=4)
    parser.add_argument("--min-samples-leaf", type=int, default=25)
    parser.add_argument("--class-weight", choices=["balanced", "none"], default="balanced")
    parser.add_argument(
        "--no-hyperparameter-tuning",
        action="store_true",
        help="fit only the configured tree depth and leaf size",
    )
    parser.add_argument("--model", type=Path, default=Path("models/reliability.joblib"))
    parser.add_argument(
        "--metrics", type=Path, default=Path("results/reliability_training_metrics.json")
    )
    parser.add_argument(
        "--generation-config", type=Path, default=Path("results/synthetic_generation.json")
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.max_files < 3:
        raise SystemExit("--max-files must be at least three to create group splits")
    if args.class_weight == "none":
        class_weight = None
    else:
        class_weight = "balanced"
    params = {
        "max_depth": args.max_depth,
        "min_samples_leaf": args.min_samples_leaf,
        "random_state": args.seed,
        "class_weight": class_weight,
    }
    actual_roots = args.corpus_root or [Path(sysconfig.get_paths()["stdlib"])]
    report = train_from_corpus(
        actual_roots,
        args.extensions,
        args.max_files,
        args.examples_per_file,
        args.max_lines,
        args.seed,
        params,
        args.model,
        args.metrics,
        args.generation_config,
        not args.no_hyperparameter_tuning,
        args.exclude_root,
    )
    print(json.dumps({key: value for key, value in report.items() if key != "models"}, indent=2))
    for judge_name, values in report["models"].items():
        print(
            f"{judge_name}: n={values['training_examples']} "
            f"classes={values['class_distribution']} "
            f"val_acc={values['validation_accuracy']} "
            f"val_precision={values['validation_precision']} "
            f"val_recall={values['validation_recall']} "
            f"brier={values['validation_brier_score']} depth={values['tree_depth']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
