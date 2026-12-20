"""Ground-truth-free feature extraction for judge candidate reliability."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping
from difflib import SequenceMatcher

from .normalize import normalize_line
from .token_judges import tokenize_line

JUDGE_NAMES = (
    "Myers-Line",
    "Minimal-Line",
    "Patience-Line",
    "Histogram-Line",
    "Myers-Token",
    "Minimal-Token",
    "Patience-Token",
    "Histogram-Token",
)

FEATURE_NAMES = (
    "old_char_count_log",
    "old_token_count_log",
    "old_occurrence_count_log",
    "new_exact_occurrence_count_log",
    "old_is_empty",
    "old_punctuation_ratio",
    "candidate_exact_match",
    "character_similarity",
    "token_similarity",
    "token_overlap",
    "relative_position_distance",
    "relative_length_difference",
    "previous_context_similarity",
    "next_context_similarity",
    "candidate_agreement_ratio",
    "distinct_candidate_ratio",
    "abstaining_judge_ratio",
    "neighbor_agreement_ratio",
    "line_judge_agreement_ratio",
    "token_judge_agreement_ratio",
)


class CandidateFeatureExtractor:
    """Extract candidate-local and ensemble-context values from observable data.

    Inputs are just the two line arrays and current judge predictions. No
    training label or dataset annotation is accepted by this API.
    """

    def __init__(
        self,
        old_lines: list[str],
        new_lines: list[str],
        judge_predictions: Mapping[str, Mapping[int, int]],
    ) -> None:
        self.old_lines = old_lines
        self.new_lines = new_lines
        self.judge_predictions = judge_predictions
        self.normalized_old = [normalize_line(line) for line in old_lines]
        self.normalized_new = [normalize_line(line) for line in new_lines]
        self.old_tokens = [tokenize_line(line) for line in old_lines]
        self.new_tokens = [tokenize_line(line) for line in new_lines]
        self.old_frequency = Counter(self.normalized_old)
        self.new_frequency = Counter(self.normalized_new)
        self._char_similarity_cache: dict[tuple[int, int], float] = {}

    def extract(self, old_line: int, candidate_new_line: int) -> dict[str, float]:
        """Build the fixed-order feature mapping for one proposed correspondence."""
        if not 1 <= old_line <= len(self.old_lines):
            raise ValueError(f"old line must be in 1..{len(self.old_lines)}")
        if not 1 <= candidate_new_line <= len(self.new_lines):
            raise ValueError(f"new line must be in 1..{len(self.new_lines)}")

        old_index = old_line - 1
        new_index = candidate_new_line - 1
        old_normalized = self.normalized_old[old_index]
        new_normalized = self.normalized_new[new_index]
        old_tokens = self.old_tokens[old_index]
        new_tokens = self.new_tokens[new_index]
        old_counts = Counter(old_tokens)
        new_counts = Counter(new_tokens)
        common_tokens = sum((old_counts & new_counts).values())
        token_total = len(old_tokens) + len(new_tokens)
        token_similarity = (2 * common_tokens / token_total) if token_total else 1.0
        token_overlap = (
            common_tokens / len(old_tokens) if old_tokens else (1.0 if not new_tokens else 0.0)
        )

        old_position = old_index / max(1, len(self.old_lines) - 1)
        new_position = new_index / max(1, len(self.new_lines) - 1)
        old_content = self.old_lines[old_index]
        punctuation_ratio = sum(
            1 for char in old_normalized if not char.isalnum() and char != "_"
        ) / max(1, len(old_normalized))

        predictions = [
            (name, mapping.get(old_line)) for name, mapping in self.judge_predictions.items()
        ]
        active = [(name, candidate) for name, candidate in predictions if candidate is not None]
        active_count = len(active)
        same_candidate = sum(candidate == candidate_new_line for _, candidate in active)
        distinct_candidates = len({candidate for _, candidate in active})
        denominator = max(1, len(self.judge_predictions))
        line_support = sum(
            name.endswith("-Line") and candidate == candidate_new_line for name, candidate in active
        )
        token_support = sum(
            name.endswith("-Token") and candidate == candidate_new_line
            for name, candidate in active
        )
        line_judges = max(1, sum(name.endswith("-Line") for name in self.judge_predictions))
        token_judges = max(1, sum(name.endswith("-Token") for name in self.judge_predictions))
        neighbor_support = self._neighbor_agreement(old_line, candidate_new_line)

        features = {
            "old_char_count_log": math.log1p(len(old_content)),
            "old_token_count_log": math.log1p(len(old_tokens)),
            "old_occurrence_count_log": math.log1p(self.old_frequency[old_normalized]),
            "new_exact_occurrence_count_log": math.log1p(self.new_frequency[old_normalized]),
            "old_is_empty": float(not old_normalized),
            "old_punctuation_ratio": punctuation_ratio,
            "candidate_exact_match": float(old_normalized == new_normalized),
            "character_similarity": self._char_similarity(old_line, candidate_new_line),
            "token_similarity": token_similarity,
            "token_overlap": token_overlap,
            "relative_position_distance": abs(old_position - new_position),
            "relative_length_difference": abs(len(old_normalized) - len(new_normalized))
            / max(1, len(old_normalized), len(new_normalized)),
            "previous_context_similarity": self._context_similarity(old_index - 1, new_index - 1),
            "next_context_similarity": self._context_similarity(old_index + 1, new_index + 1),
            "candidate_agreement_ratio": same_candidate / denominator,
            "distinct_candidate_ratio": distinct_candidates / denominator,
            "abstaining_judge_ratio": (len(self.judge_predictions) - active_count) / denominator,
            "neighbor_agreement_ratio": neighbor_support / denominator,
            "line_judge_agreement_ratio": line_support / line_judges,
            "token_judge_agreement_ratio": token_support / token_judges,
        }
        if tuple(features) != FEATURE_NAMES:
            raise RuntimeError("Feature extraction order drifted from FEATURE_NAMES")
        return features

    def extract_all(self) -> dict[str, dict[int, dict[str, float]]]:
        """Extract one feature vector per non-abstaining judge proposal."""
        result: dict[str, dict[int, dict[str, float]]] = {}
        for judge_name, predictions in self.judge_predictions.items():
            result[judge_name] = {
                old_line: self.extract(old_line, new_line)
                for old_line, new_line in predictions.items()
            }
        return result

    def vector(self, old_line: int, candidate_new_line: int) -> list[float]:
        """Return a numeric vector in the persisted feature order."""
        features = self.extract(old_line, candidate_new_line)
        return [features[name] for name in FEATURE_NAMES]

    def _char_similarity(self, old_line: int, new_line: int) -> float:
        key = (old_line, new_line)
        if key not in self._char_similarity_cache:
            self._char_similarity_cache[key] = SequenceMatcher(
                None,
                self.normalized_old[old_line - 1],
                self.normalized_new[new_line - 1],
                autojunk=False,
            ).ratio()
        return self._char_similarity_cache[key]

    def _context_similarity(self, old_index: int, new_index: int) -> float:
        if not (
            0 <= old_index < len(self.normalized_old) and 0 <= new_index < len(self.normalized_new)
        ):
            return 0.0
        old_line = old_index + 1
        new_line = new_index + 1
        return self._char_similarity(old_line, new_line)

    def _neighbor_agreement(self, old_line: int, new_line: int) -> int:
        agreeing_judges = 0
        for predictions in self.judge_predictions.values():
            agrees = any(
                predictions.get(old_neighbor) == new_neighbor
                for old_neighbor, new_neighbor in (
                    (old_line - 1, new_line - 1),
                    (old_line + 1, new_line + 1),
                )
                if old_neighbor >= 1 and new_neighbor >= 1
            )
            agreeing_judges += agrees
        return agreeing_judges


def extract_candidate_features(
    old_lines: list[str],
    new_lines: list[str],
    judge_predictions: Mapping[str, Mapping[int, int]],
    old_line: int,
    candidate_new_line: int,
) -> dict[str, float]:
    """Stateless convenience wrapper for one line/candidate feature vector."""
    return CandidateFeatureExtractor(old_lines, new_lines, judge_predictions).extract(
        old_line,
        candidate_new_line,
    )
