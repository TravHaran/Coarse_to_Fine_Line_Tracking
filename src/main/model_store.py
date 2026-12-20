"""Versioned persistence and compatibility checks for reliability models.

Joblib artifacts use pickle-based serialization. Never load a model obtained
from an untrusted source; callers must opt in explicitly.
"""

from __future__ import annotations

import os
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from typing import Any

from .features import FEATURE_NAMES, JUDGE_NAMES

SCHEMA_VERSION = 1


class ModelCompatibilityError(ValueError):
    """The serialized artifact does not match the current feature/judge API."""


class UntrustedModelError(PermissionError):
    """Raised unless the caller explicitly marks a joblib model as trusted."""


@dataclass
class ConstantProbabilityModel:
    """Small estimator-compatible fallback for one-class or empty judge data."""

    probability_correct: float
    n_features: int

    def __post_init__(self) -> None:
        self.classes_ = [1] if self.probability_correct >= 1.0 else [0]
        self.n_features_in_ = self.n_features
        self.feature_importances_ = [0.0] * self.n_features
        self.tree_depth_ = 0

    def predict_proba(self, features: list[list[float]]) -> list[list[float]]:
        return [[1.0] for _ in features]

    def predict(self, features: list[list[float]]) -> list[int]:
        value = int(self.probability_correct >= 0.5)
        return [value for _ in features]


def correct_class_probability(model: Any, feature_vector: list[float]) -> float:
    """Return the probability for class 1 even when a model saw one class."""
    classes = list(getattr(model, "classes_", []))
    if 1 not in classes:
        return 0.0
    probabilities = model.predict_proba([feature_vector])[0]
    return float(probabilities[classes.index(1)])


def save_reliability_bundle(bundle: Mapping[str, Any], path: str | Path) -> Path:
    """Atomically serialize a validated model artifact using joblib."""
    _validate_bundle(bundle)
    try:
        import joblib
    except ImportError as error:
        raise RuntimeError("ML dependencies are missing; install requirements-ml.txt") from error

    destination = Path(path).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            prefix=f".{destination.name}.",
            suffix=".tmp",
            dir=str(destination.parent),
            delete=False,
        ) as temporary_file:
            temporary_path = temporary_file.name
        joblib.dump(dict(bundle), temporary_path)
        os.replace(temporary_path, destination)
    finally:
        if temporary_path and os.path.exists(temporary_path):
            os.unlink(temporary_path)
    return destination


def load_reliability_bundle(
    path: str | Path,
    *,
    trusted: bool = False,
) -> dict[str, Any]:
    """Load only an explicitly trusted artifact and validate its interface.

    Because joblib can execute code during deserialization, a path alone is not
    sufficient: callers must consciously pass ``trusted=True``.
    """
    if not trusted:
        raise UntrustedModelError(
            "Refusing to load a joblib artifact unless you trust its source; "
            "pass trusted=True only for a model you created or reviewed"
        )
    source = Path(path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"Reliability model not found: {source}")
    try:
        import joblib
    except ImportError as error:
        raise RuntimeError("ML dependencies are missing; install requirements-ml.txt") from error
    try:
        bundle = joblib.load(source)
    except Exception as error:
        raise ModelCompatibilityError(
            f"Unable to read reliability model {source}: {error}"
        ) from error
    if not isinstance(bundle, dict):
        raise ModelCompatibilityError("Reliability model artifact must contain a dictionary")
    _validate_bundle(bundle)
    recorded_sklearn = bundle.get("dependency_versions", {}).get("scikit-learn")
    if recorded_sklearn:
        try:
            runtime_sklearn = metadata.version("scikit-learn")
        except metadata.PackageNotFoundError as error:
            raise RuntimeError(
                "scikit-learn is required to load this model; install requirements-ml.txt"
            ) from error
        if _major_minor(recorded_sklearn) != _major_minor(runtime_sklearn):
            raise ModelCompatibilityError(
                f"Model was trained with scikit-learn {recorded_sklearn}, but runtime has {runtime_sklearn}; "
                "install the recorded version or retrain the model"
            )
    return bundle


def _validate_bundle(bundle: Mapping[str, Any]) -> None:
    required = {
        "schema_version",
        "feature_names",
        "judge_names",
        "models",
        "hyperparameters",
        "training_corpus_config",
        "random_seed",
        "dependency_versions",
        "validation_metrics",
        "minimum_candidate_weight",
    }
    missing = required - set(bundle)
    if missing:
        raise ModelCompatibilityError(f"Reliability model is missing fields: {sorted(missing)}")
    if bundle["schema_version"] != SCHEMA_VERSION:
        raise ModelCompatibilityError(
            f"Unsupported model schema {bundle['schema_version']}; expected {SCHEMA_VERSION}"
        )
    if tuple(bundle["feature_names"]) != FEATURE_NAMES:
        raise ModelCompatibilityError("Model feature names/order do not match this application")
    if tuple(bundle["judge_names"]) != JUDGE_NAMES:
        raise ModelCompatibilityError("Model judge names/order do not match this application")
    models = bundle["models"]
    if not isinstance(models, Mapping) or set(models) != set(JUDGE_NAMES):
        raise ModelCompatibilityError(
            "Model artifact must contain exactly one model for each of the eight judges"
        )
    for name in JUDGE_NAMES:
        if not callable(getattr(models[name], "predict_proba", None)):
            raise ModelCompatibilityError(f"Model for {name} does not implement predict_proba")


def _major_minor(version: str) -> tuple[int, int]:
    try:
        parts = version.split(".")
        return int(parts[0]), int(parts[1])
    except (ValueError, IndexError) as error:
        raise ModelCompatibilityError(
            f"Unrecognized scikit-learn version string: {version!r}"
        ) from error
