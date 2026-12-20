"""Generate judge-candidate training rows from synthetic ID-based truth."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence, Union

from .diff_engine import DiffResult, complete_result, validate_result
from .features import CandidateFeatureExtractor
from .line_judges import GitLineJudge, line_judges
from .movement import detect_moved_lines
from .synthetic_data import SyntheticPair
from .token_judges import GitTokenJudge, token_judges

Judge = Union[GitLineJudge, GitTokenJudge]


@dataclass(frozen=True)
class ReliabilityExample:
    """One proposed judge mapping with feature vector, label, and provenance."""

    judge_name: str
    source_id: str
    old_line: int
    candidate_new_line: int
    features: dict[str, float]
    label: int
    mutation_categories: tuple[str, ...]


def default_judges() -> list[Judge]:
    """Return the standard eight judges in stable persisted order."""
    return line_judges() + token_judges()


def run_judge_predictions(
    old_lines: list[str],
    new_lines: list[str],
    judges: Sequence[Judge] | None = None,
    use_movement: bool = True,
) -> dict[str, dict[int, int]]:
    """Generate the same observable judge maps used by training and inference."""
    selected_judges = list(judges) if judges is not None else default_judges()
    names = [judge.name for judge in selected_judges]
    if len(names) != len(set(names)):
        raise ValueError("Judge names must be unique")
    predictions: dict[str, dict[int, int]] = {}
    for judge in selected_judges:
        result: DiffResult = judge.diff(old_lines, new_lines)
        validate_result(result, len(old_lines), len(new_lines))
        mapping = dict(result[0])
        if use_movement:
            mapping = detect_moved_lines(old_lines, new_lines, mapping)
            validate_result(
                complete_result(mapping, old_lines, new_lines), len(old_lines), len(new_lines)
            )
        predictions[judge.name] = mapping
    return predictions


def build_labeled_examples(
    pairs: Sequence[SyntheticPair],
    judges: Sequence[Judge] | None = None,
    use_movement: bool = True,
) -> list[ReliabilityExample]:
    """Run each judge and label only its non-abstaining candidate proposals.

    Ground truth is consulted only after predictions and observable features
    have been generated. Abstentions create no negative examples.
    """
    selected_judges = list(judges) if judges is not None else default_judges()
    examples: list[ReliabilityExample] = []
    for pair in pairs:
        old_lines = pair.old_content()
        new_lines = pair.new_content()
        predictions = run_judge_predictions(old_lines, new_lines, selected_judges, use_movement)
        feature_extractor = CandidateFeatureExtractor(old_lines, new_lines, predictions)
        categories_by_old_id: dict[int, set[str]] = {}
        for event in pair.events:
            for original_id in event.original_ids:
                categories_by_old_id.setdefault(original_id, set()).add(event.category)

        for judge_name in (judge.name for judge in selected_judges):
            for old_line, candidate_new_line in predictions[judge_name].items():
                # Extract features before looking up any labels. This keeps the
                # inference feature API strictly free of ground-truth inputs.
                features = feature_extractor.extract(old_line, candidate_new_line)
                correct_line = pair.ground_truth.get(old_line, -1)
                label = int(correct_line == candidate_new_line)
                original_id = pair.old_lines[old_line - 1].original_id
                line_categories = (
                    tuple(sorted(categories_by_old_id.get(original_id, set())))
                    if original_id is not None
                    else ()
                )
                examples.append(
                    ReliabilityExample(
                        judge_name,
                        pair.source_id,
                        old_line,
                        candidate_new_line,
                        features,
                        label,
                        line_categories or pair.mutation_categories,
                    )
                )
    return examples


def validate_split_isolation(
    splits: Mapping[str, Sequence[SyntheticPair]],
) -> None:
    """Raise if an original source file occurs in more than one split."""
    owners: dict[str, str] = {}
    for split_name, pairs in splits.items():
        for pair in pairs:
            previous = owners.get(pair.source_id)
            if previous is not None and previous != split_name:
                raise ValueError(
                    f"Source file {pair.source_id!r} appears in both {previous!r} and {split_name!r} splits"
                )
            owners[pair.source_id] = split_name


def examples_by_judge(
    examples: Sequence[ReliabilityExample],
) -> dict[str, list[ReliabilityExample]]:
    """Group proposed-candidate rows by judge without adding abstentions."""
    grouped: dict[str, list[ReliabilityExample]] = {}
    for example in examples:
        grouped.setdefault(example.judge_name, []).append(example)
    return grouped
