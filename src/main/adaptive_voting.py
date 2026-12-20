"""Per-line reliability-weighted aggregation and one-to-one conflict resolution."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass


@dataclass(frozen=True)
class WeightedLineDecision:
    """Explainable evidence for an individual old-line decision."""

    old_line: int
    judge_predictions: dict[str, int | None]
    judge_reliabilities: dict[str, float | None]
    normalized_judge_weights: dict[str, float]
    candidate_weights: dict[int, float]
    candidate_shares: dict[int, float]
    winner: int | None
    winning_weight: float
    winning_share: float
    accepted: bool
    status: str


@dataclass(frozen=True)
class MappingConflict:
    """Multiple old lines proposed the same destination after local voting."""

    new_line: int
    old_lines: tuple[int, ...]
    winning_old_line: int | None
    status: str


@dataclass(frozen=True)
class AdaptiveVotingResult:
    """Accepted final map and all individual/conflict explanations."""

    mapping: dict[int, int]
    decisions: dict[int, WeightedLineDecision]
    conflicts: tuple[MappingConflict, ...]
    threshold_share: float
    minimum_candidate_weight: float


def adaptive_weighted_vote(
    judge_predictions: Mapping[str, Mapping[int, int]],
    judge_reliabilities: Mapping[str, Mapping[int, float]],
    old_line_count: int,
    threshold_share: float = 0.5,
    minimum_candidate_weight: float = 0.5,
) -> AdaptiveVotingResult:
    """Select a per-old-line candidate by its active reliability-weight share.

    Candidate weight is the sum of the active judges' per-line reliability
    estimates. Candidate share is its weight divided by the total active
    reliability mass; that share is a decision score, not a calibrated
    probability that the final mapping is correct. Abstentions add no weight.
    """
    if old_line_count < 0:
        raise ValueError("old_line_count cannot be negative")
    if not 0 <= threshold_share < 1:
        raise ValueError("threshold_share must be in [0, 1)")
    if minimum_candidate_weight < 0 or not math.isfinite(minimum_candidate_weight):
        raise ValueError("minimum_candidate_weight must be a finite nonnegative number")
    judge_names = list(judge_predictions)
    if not judge_names:
        raise ValueError("At least one judge is required")
    if set(judge_reliabilities) != set(judge_names):
        raise ValueError("Predictions and reliability estimates must have the same judge names")

    decisions: dict[int, WeightedLineDecision] = {}
    accepted_candidates: dict[int, tuple[int, float, float]] = {}
    for old_line in range(1, old_line_count + 1):
        per_judge_predictions: dict[str, int | None] = {}
        per_judge_reliability: dict[str, float | None] = {}
        active_weights: dict[str, float] = {}
        candidate_weights: dict[int, float] = {}
        for name in judge_names:
            candidate = judge_predictions[name].get(old_line)
            if candidate is None:
                per_judge_predictions[name] = None
                per_judge_reliability[name] = None
                continue
            if type(candidate) is not int or candidate < 1:
                raise ValueError(f"Judge {name!r} proposed invalid new line {candidate!r}")
            reliability = judge_reliabilities[name].get(old_line)
            if reliability is None:
                raise ValueError(
                    f"Missing reliability estimate for active judge {name!r}, old line {old_line}"
                )
            reliability = float(reliability)
            if not math.isfinite(reliability) or not 0 <= reliability <= 1:
                raise ValueError(
                    f"Reliability for judge {name!r}, old line {old_line} must be in [0, 1]"
                )
            per_judge_predictions[name] = candidate
            per_judge_reliability[name] = reliability
            active_weights[name] = reliability
            candidate_weights[candidate] = candidate_weights.get(candidate, 0.0) + reliability

        total_weight = sum(active_weights.values())
        normalized = {
            name: (weight / total_weight if total_weight > 0 else 0.0)
            for name, weight in active_weights.items()
        }
        if total_weight == 0:
            candidate_shares: dict[int, float] = {candidate: 0.0 for candidate in candidate_weights}
            winner = None
            winning_weight = 0.0
            winning_share = 0.0
            accepted = False
            status = "zero-reliability"
        else:
            candidate_shares = {
                candidate: weight / total_weight for candidate, weight in candidate_weights.items()
            }
            top_share = max(candidate_shares.values(), default=0.0)
            top_candidates = [
                candidate
                for candidate, share in candidate_shares.items()
                if math.isclose(share, top_share, rel_tol=0.0, abs_tol=1e-12)
            ]
            winner = top_candidates[0] if len(top_candidates) == 1 else None
            winning_share = top_share
            winning_weight = candidate_weights.get(winner, 0.0) if winner is not None else 0.0
            if winner is None:
                accepted = False
                status = "tied-candidates"
            elif winning_share <= threshold_share:
                accepted = False
                status = "insufficient-weight-share"
            elif winning_weight < minimum_candidate_weight:
                accepted = False
                status = "insufficient-absolute-weight"
            else:
                accepted = True
                status = "accepted"
                accepted_candidates[old_line] = (winner, winning_share, winning_weight)

        decisions[old_line] = WeightedLineDecision(
            old_line,
            per_judge_predictions,
            per_judge_reliability,
            normalized,
            dict(sorted(candidate_weights.items())),
            dict(sorted(candidate_shares.items())),
            winner,
            winning_weight,
            winning_share,
            accepted,
            status,
        )

    claims_by_new: dict[int, list[int]] = {}
    for old_line, (new_line, _, _) in accepted_candidates.items():
        claims_by_new.setdefault(new_line, []).append(old_line)

    final_mapping: dict[int, int] = {}
    conflicts: list[MappingConflict] = []
    for new_line, claimants in sorted(claims_by_new.items()):
        if len(claimants) == 1:
            final_mapping[claimants[0]] = new_line
            continue
        ranked = sorted(
            claimants,
            key=lambda old: (
                -accepted_candidates[old][1],
                -accepted_candidates[old][2],
            ),
        )
        first_evidence = accepted_candidates[ranked[0]][1:]
        second_evidence = accepted_candidates[ranked[1]][1:]
        if all(
            math.isclose(first, second, rel_tol=0.0, abs_tol=1e-12)
            for first, second in zip(first_evidence, second_evidence)
        ):
            for old_line in claimants:
                decisions[old_line] = _set_status(decisions[old_line], "unresolved-conflict-tie")
            conflicts.append(
                MappingConflict(new_line, tuple(sorted(claimants)), None, "tied-evidence")
            )
            continue

        winner_old = ranked[0]
        final_mapping[winner_old] = new_line
        for old_line in claimants:
            if old_line != winner_old:
                decisions[old_line] = _set_status(decisions[old_line], "unresolved-conflict-lost")
        conflicts.append(
            MappingConflict(
                new_line, tuple(sorted(claimants)), winner_old, "strongest-evidence-wins"
            )
        )

    return AdaptiveVotingResult(
        dict(sorted(final_mapping.items())),
        decisions,
        tuple(conflicts),
        threshold_share,
        minimum_candidate_weight,
    )


def _set_status(decision: WeightedLineDecision, status: str) -> WeightedLineDecision:
    return WeightedLineDecision(
        decision.old_line,
        decision.judge_predictions,
        decision.judge_reliabilities,
        decision.normalized_judge_weights,
        decision.candidate_weights,
        decision.candidate_shares,
        decision.winner,
        decision.winning_weight,
        decision.winning_share,
        False,
        status,
    )
