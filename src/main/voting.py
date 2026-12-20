"""Strict-threshold line correspondence voting for independent judges."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping
from dataclasses import dataclass


@dataclass(frozen=True)
class VoteRecord:
    """Explainable vote accounting for one old source line."""

    old_line: int
    judge_predictions: dict[str, int | None]
    candidate_counts: dict[int, int]
    winner: int | None
    votes_for_winner: int
    total_judges: int
    confidence: float
    accepted: bool
    status: str


@dataclass(frozen=True)
class VotingResult:
    """Accepted one-to-one mappings and decisions for all old lines."""

    mapping: dict[int, int]
    records: dict[int, VoteRecord]
    threshold: int


def strict_majority_threshold(judge_count: int) -> int:
    """Return the minimum strict-majority count for an ensemble size."""
    if judge_count < 1:
        raise ValueError("At least one judge is required")
    return judge_count // 2 + 1


def aggregate_votes(
    judge_predictions: Mapping[str, Mapping[int, int]],
    old_line_count: int | None = None,
    threshold: int | None = None,
) -> VotingResult:
    """Aggregate judge maps without guessing through candidate-vote ties.

    Abstentions are absent mapping entries and do not lower the threshold. The
    default is a strict majority of all provided judges (5/8 or 3/4). If a
    caller experiments with a lower threshold, new-line collisions are
    resolved deterministically by vote count, confidence, then old line number.
    At a strict-majority threshold, exact collision ties remain unresolved.
    """
    judge_names = list(judge_predictions)
    judge_count = len(judge_names)
    if judge_count == 0:
        raise ValueError("At least one judge prediction is required")
    required_votes = strict_majority_threshold(judge_count) if threshold is None else threshold
    if not 1 <= required_votes <= judge_count:
        raise ValueError("threshold must be between one and the number of judges")

    discovered_lines = {
        old_line for predictions in judge_predictions.values() for old_line in predictions
    }
    maximum_line = (
        old_line_count if old_line_count is not None else max(discovered_lines, default=0)
    )
    if maximum_line < 0:
        raise ValueError("old_line_count cannot be negative")

    records: dict[int, VoteRecord] = {}
    provisional: dict[int, int] = {}
    for old_line in range(1, maximum_line + 1):
        per_judge: dict[str, int | None] = {}
        counts: Counter[int] = Counter()
        for name in judge_names:
            candidate = judge_predictions[name].get(old_line)
            if candidate is not None:
                if type(candidate) is not int or candidate < 1:
                    raise ValueError(f"Judge {name!r} proposed invalid new line {candidate!r}")
                per_judge[name] = candidate
                counts[candidate] += 1
            else:
                per_judge[name] = None

        maximum_votes = max(counts.values(), default=0)
        top_candidates = [
            candidate for candidate, count in counts.items() if count == maximum_votes
        ]
        winner = top_candidates[0] if maximum_votes and len(top_candidates) == 1 else None
        accepted = winner is not None and maximum_votes >= required_votes
        if accepted:
            provisional[old_line] = winner
            status = "accepted"
        elif winner is None and maximum_votes:
            status = "tied-candidates"
        else:
            status = "insufficient-votes"
        records[old_line] = VoteRecord(
            old_line=old_line,
            judge_predictions=per_judge,
            candidate_counts=dict(sorted(counts.items())),
            winner=winner,
            votes_for_winner=maximum_votes,
            total_judges=judge_count,
            confidence=maximum_votes / judge_count,
            accepted=accepted,
            status=status,
        )

    claims_by_new: dict[int, list[int]] = defaultdict(list)
    for old_line, new_line in provisional.items():
        claims_by_new[new_line].append(old_line)

    accepted_mapping: dict[int, int] = {}
    for new_line, claimants in claims_by_new.items():
        if len(claimants) == 1:
            accepted_mapping[claimants[0]] = new_line
            continue

        ranked = sorted(
            claimants,
            key=lambda old: (
                -records[old].votes_for_winner,
                -records[old].confidence,
                old,
            ),
        )
        top_support = records[ranked[0]].votes_for_winner
        second_support = records[ranked[1]].votes_for_winner
        if (
            required_votes >= strict_majority_threshold(judge_count)
            and top_support == second_support
        ):
            for old_line in claimants:
                records[old_line] = _with_status(records[old_line], "target-conflict")
            continue
        winner_old = ranked[0]
        accepted_mapping[winner_old] = new_line
        for old_line in claimants:
            if old_line == winner_old:
                records[old_line] = _with_status(records[old_line], "accepted")
            else:
                records[old_line] = _with_status(records[old_line], "target-conflict")

    return VotingResult(accepted_mapping, records, required_votes)


def _with_status(record: VoteRecord, status: str) -> VoteRecord:
    return VoteRecord(
        old_line=record.old_line,
        judge_predictions=record.judge_predictions,
        candidate_counts=record.candidate_counts,
        winner=record.winner,
        votes_for_winner=record.votes_for_winner,
        total_judges=record.total_judges,
        confidence=record.confidence,
        accepted=status == "accepted",
        status=status,
    )
