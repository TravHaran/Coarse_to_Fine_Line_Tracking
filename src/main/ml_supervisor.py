"""Per-line ML reliability supervisor over the existing eight judges."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence, Union

from .adaptive_voting import AdaptiveVotingResult, adaptive_weighted_vote
from .diff_engine import DiffResult, complete_result, validate_result
from .features import FEATURE_NAMES, JUDGE_NAMES, CandidateFeatureExtractor
from .line_judges import GitLineJudge, line_judges
from .model_store import correct_class_probability
from .reliability_data import run_judge_predictions
from .token_judges import GitTokenJudge, token_judges

Judge = Union[GitLineJudge, GitTokenJudge]


@dataclass(frozen=True)
class MLPredictionReport:
    """All judge proposals, feature values, reliability scores, and decisions."""

    judge_predictions: dict[str, dict[int, int]]
    features: dict[str, dict[int, dict[str, float]]]
    judge_reliabilities: dict[str, dict[int, float]]
    voting: AdaptiveVotingResult


class MLReliabilitySupervisor:
    """Apply trained, per-judge probability estimators before weighted voting."""

    def __init__(
        self,
        model_bundle,
        judges: Sequence[Judge] | None = None,
        use_movement: bool = True,
        threshold_share: float = 0.5,
        minimum_candidate_weight: float | None = None,
    ) -> None:
        self.judges = list(judges) if judges is not None else line_judges() + token_judges()
        names = tuple(judge.name for judge in self.judges)
        if names != JUDGE_NAMES:
            raise ValueError(f"ML supervisor requires judges in persisted order: {JUDGE_NAMES}")
        if tuple(model_bundle.get("feature_names", ())) != FEATURE_NAMES:
            raise ValueError("Reliability model feature names/order are incompatible")
        if tuple(model_bundle.get("judge_names", ())) != JUDGE_NAMES:
            raise ValueError("Reliability model judge names/order are incompatible")
        models = model_bundle.get("models")
        if not isinstance(models, dict) or set(models) != set(JUDGE_NAMES):
            raise ValueError("Reliability model bundle must contain exactly eight judge models")
        if threshold_share != 0.5:
            raise ValueError(
                "The initial adaptive supervisor uses a strict >50% weighted-share threshold"
            )

        self.models = models
        self.use_movement = use_movement
        self.threshold_share = threshold_share
        self.minimum_candidate_weight = (
            float(model_bundle.get("minimum_candidate_weight", 0.5))
            if minimum_candidate_weight is None
            else float(minimum_candidate_weight)
        )
        if self.minimum_candidate_weight < 0:
            raise ValueError("minimum_candidate_weight cannot be negative")

    def analyze(self, old_lines: list[str], new_lines: list[str]) -> MLPredictionReport:
        """Recalculate features/probabilities for every old-line proposal."""
        predictions = run_judge_predictions(
            old_lines,
            new_lines,
            judges=self.judges,
            use_movement=self.use_movement,
        )
        extractor = CandidateFeatureExtractor(old_lines, new_lines, predictions)
        feature_rows = extractor.extract_all()
        reliabilities: dict[str, dict[int, float]] = {name: {} for name in JUDGE_NAMES}
        for judge_name in JUDGE_NAMES:
            model = self.models[judge_name]
            for old_line, values in feature_rows[judge_name].items():
                vector = [float(values[name]) for name in FEATURE_NAMES]
                reliabilities[judge_name][old_line] = correct_class_probability(model, vector)

        voting = adaptive_weighted_vote(
            predictions,
            reliabilities,
            len(old_lines),
            threshold_share=self.threshold_share,
            minimum_candidate_weight=self.minimum_candidate_weight,
        )
        return MLPredictionReport(predictions, feature_rows, reliabilities, voting)

    def diff(self, old_lines: list[str], new_lines: list[str]) -> DiffResult:
        """Return the standard diff-engine tuple; unresolved lines remain unmatched."""
        report = self.analyze(old_lines, new_lines)
        mapping = report.voting.mapping
        result = complete_result(mapping, old_lines, new_lines)
        validate_result(result, len(old_lines), len(new_lines))
        return result


def default_model_judges() -> list[Judge]:
    """Return fresh judge instances in artifact order."""
    return line_judges() + token_judges()
