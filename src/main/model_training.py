"""Fit the per-judge estimators and collect validation metrics."""

from __future__ import annotations

import platform
import statistics
from collections import Counter
from collections.abc import Mapping, Sequence
from importlib import metadata
from time import perf_counter
from typing import Any

from .features import FEATURE_NAMES, JUDGE_NAMES
from .model_store import (
    SCHEMA_VERSION,
    ConstantProbabilityModel,
    correct_class_probability,
)
from .reliability_data import ReliabilityExample

DEFAULT_HYPERPARAMETERS = {
    "max_depth": 4,
    "min_samples_leaf": 25,
    "random_state": 42,
    "class_weight": "balanced",
}


def train_reliability_models(
    training_examples: Sequence[ReliabilityExample],
    validation_examples: Sequence[ReliabilityExample],
    hyperparameters: Mapping[str, Any] | None = None,
    random_seed: int = 42,
    training_corpus_config: Mapping[str, Any] | None = None,
    minimum_candidate_weight: float = 0.5,
    tune_hyperparameters: bool = True,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Fit eight probability estimators and compute validation diagnostics.

    A single-class or empty judge training set gets a constant-probability
    fallback; otherwise it gets a shallow scikit-learn decision tree.
    """
    if not 0 <= minimum_candidate_weight:
        raise ValueError("minimum_candidate_weight cannot be negative")
    params = dict(DEFAULT_HYPERPARAMETERS)
    if hyperparameters:
        params.update(hyperparameters)
    train_by_judge = _group_examples(training_examples)
    validation_by_judge = _group_examples(validation_examples)
    models: dict[str, Any] = {}
    metrics: dict[str, Any] = {}

    try:
        from sklearn.metrics import (
            accuracy_score,
            brier_score_loss,
            f1_score,
            precision_score,
            recall_score,
        )
        from sklearn.tree import DecisionTreeClassifier
    except ImportError as error:
        raise RuntimeError("scikit-learn is required; install requirements-ml.txt") from error

    for judge_name in JUDGE_NAMES:
        train_rows = train_by_judge.get(judge_name, [])
        validation_rows = validation_by_judge.get(judge_name, [])
        train_X = [_feature_vector(example) for example in train_rows]
        train_y = [example.label for example in train_rows]
        class_distribution = dict(sorted(Counter(train_y).items()))
        started = perf_counter()
        validation_y = [example.label for example in validation_rows]
        validation_X = [_feature_vector(example) for example in validation_rows]

        if len(set(train_y)) < 2:
            constant_probability = float(train_y[0]) if train_y else 0.0
            model = ConstantProbabilityModel(constant_probability, len(FEATURE_NAMES))
            selected_params = {
                "kind": "constant_probability",
                "probability_correct": constant_probability,
            }
        else:
            depth_candidates = _parameter_candidates(
                int(params["max_depth"]), tune_hyperparameters, leaf=False
            )
            leaf_candidates = _parameter_candidates(
                int(params["min_samples_leaf"]), tune_hyperparameters, leaf=True
            )
            fitted_candidates = []
            for depth in depth_candidates:
                for leaf_size in leaf_candidates:
                    candidate = DecisionTreeClassifier(
                        max_depth=depth,
                        min_samples_leaf=leaf_size,
                        random_state=int(params["random_state"]),
                        class_weight=params.get("class_weight", "balanced"),
                    )
                    candidate.fit(train_X, train_y)
                    probabilities = [
                        correct_class_probability(candidate, row) for row in validation_X
                    ]
                    predicted_labels = [int(value >= 0.5) for value in probabilities]
                    if validation_y:
                        brier = float(brier_score_loss(validation_y, probabilities))
                        f1 = float(f1_score(validation_y, predicted_labels, zero_division=0))
                    else:
                        brier, f1 = float("inf"), 0.0
                    fitted_candidates.append((brier, -f1, depth, leaf_size, candidate))
            _, _, selected_depth, selected_leaf, model = min(
                fitted_candidates,
                key=lambda values: values[:4],
            )
            selected_params = {
                "kind": "decision_tree",
                "max_depth": selected_depth,
                "min_samples_leaf": selected_leaf,
                "random_state": int(params["random_state"]),
                "class_weight": params.get("class_weight", "balanced"),
                "selection_metric": "validation_brier_score_then_f1",
            }
        training_seconds = perf_counter() - started
        models[judge_name] = model

        validation_probabilities = [correct_class_probability(model, row) for row in validation_X]
        validation_predictions = [
            int(probability >= 0.5) for probability in validation_probabilities
        ]
        if validation_y:
            accuracy = float(accuracy_score(validation_y, validation_predictions))
            precision = float(
                precision_score(validation_y, validation_predictions, zero_division=0)
            )
            recall = float(recall_score(validation_y, validation_predictions, zero_division=0))
            brier = float(brier_score_loss(validation_y, validation_probabilities))
        else:
            accuracy = precision = recall = brier = None

        importance_values = list(getattr(model, "feature_importances_", [0.0] * len(FEATURE_NAMES)))
        importance = {name: float(value) for name, value in zip(FEATURE_NAMES, importance_values)}
        tree = getattr(model, "tree_", None)
        metrics[judge_name] = {
            "training_examples": len(train_rows),
            "class_distribution": {
                "incorrect": class_distribution.get(0, 0),
                "correct": class_distribution.get(1, 0),
            },
            "validation_examples": len(validation_rows),
            "validation_class_distribution": {
                "incorrect": Counter(validation_y).get(0, 0),
                "correct": Counter(validation_y).get(1, 0),
            },
            "training_time_seconds": training_seconds,
            "validation_accuracy": accuracy,
            "validation_precision": precision,
            "validation_recall": recall,
            "validation_brier_score": brier,
            "validation_probability_mean": (
                statistics.mean(validation_probabilities) if validation_probabilities else None
            ),
            "feature_importance": importance,
            "tree_depth": int(tree.max_depth) if tree is not None else 0,
            "model_kind": "decision_tree" if tree is not None else "constant_probability",
            "selected_hyperparameters": selected_params,
        }

    bundle: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "model_kind": "per_judge_decision_tree_reliability",
        "feature_names": FEATURE_NAMES,
        "judge_names": JUDGE_NAMES,
        "models": models,
        "hyperparameters": params,
        "hyperparameter_tuning": {
            "enabled": tune_hyperparameters,
            "selection_metric": "validation_brier_score_then_f1",
            "max_depth_candidates": _parameter_candidates(
                int(params["max_depth"]), tune_hyperparameters, leaf=False
            ),
            "min_samples_leaf_candidates": _parameter_candidates(
                int(params["min_samples_leaf"]), tune_hyperparameters, leaf=True
            ),
        },
        "per_judge_hyperparameters": {
            name: values["selected_hyperparameters"] for name, values in metrics.items()
        },
        "training_corpus_config": dict(training_corpus_config or {}),
        "random_seed": random_seed,
        "dependency_versions": {
            "python": platform.python_version(),
            "scikit-learn": metadata.version("scikit-learn"),
            "joblib": metadata.version("joblib"),
        },
        "validation_metrics": metrics,
        "minimum_candidate_weight": float(minimum_candidate_weight),
        "decision_threshold_selection": "initial default; validation-grid selection is performed by adaptive benchmark tooling",
    }
    return bundle, metrics


def _group_examples(examples: Sequence[ReliabilityExample]) -> dict[str, list[ReliabilityExample]]:
    grouped: dict[str, list[ReliabilityExample]] = {}
    for example in examples:
        grouped.setdefault(example.judge_name, []).append(example)
    return grouped


def _feature_vector(example: ReliabilityExample) -> list[float]:
    if tuple(example.features) != FEATURE_NAMES:
        raise ValueError("Training example feature order is incompatible with the model schema")
    return [float(example.features[name]) for name in FEATURE_NAMES]


def _parameter_candidates(base: int, tune: bool, leaf: bool) -> list[int]:
    if not tune:
        return [base]
    if leaf:
        candidates = [max(1, base // 2), base, base * 2]
    else:
        candidates = [max(1, base - 1), base, base + 1]
    return sorted(set(candidates))
