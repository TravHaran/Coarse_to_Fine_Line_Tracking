"""Line-level anchors and votes from the four line and four token judges."""

from collections import Counter

from ..voting import aggregate_votes

Mapping = dict[int, int]
Predictions = dict[str, Mapping]
Votes = dict[int, Counter[int]]


def unique_claims(proposals: Mapping) -> Mapping:
    """Leave a destination undecided when two sources claim it in the same pass."""
    counts = Counter(proposals.values())
    return {i: j for i, j in proposals.items() if counts[j] == 1}


def aggregate_candidates(predictions: Predictions, num_old_lines: int) -> Votes:
    votes = {i: Counter() for i in range(1, num_old_lines + 1)}
    for mapping in predictions.values():
        for i, j in mapping.items():
            votes[i][j] += 1
    return votes


def confidence_gate(
    old: list[str], new: list[str], predictions: Predictions, judge_count: int
) -> tuple[Mapping, set[int]]:
    """Accept only unanimous, unique exact pairs with no competing claim."""
    votes = aggregate_candidates(predictions, len(old))
    claims = Counter(j for candidates in votes.values() for j in candidates)
    old_count, new_count = Counter(old), Counter(new)
    anchors = {}
    for i, candidates in votes.items():
        if len(candidates) != 1:
            continue
        j, support = next(iter(candidates.items()))
        text = old[i - 1]
        if (
            support == judge_count
            and claims[j] == 1
            and text == new[j - 1]
            and old_count[text] == new_count[text] == 1
        ):
            anchors[i] = j
    return anchors, set(votes) - anchors.keys()


def recover_exact_matches(
    old: list[str], new: list[str], accepted: Mapping, uncertain: set[int]
) -> Mapping:
    """Look across the whole file, since moved methods can cross other matches."""
    old_count, new_count = Counter(old), Counter(new)
    reserved = set(accepted.values())
    index = {
        text: j
        for j, text in enumerate(new, 1)
        if text.strip() and new_count[text] == 1 and j not in reserved
    }
    return {
        i: index[old[i - 1]]
        for i in uncertain
        if old_count[old[i - 1]] == 1 and old[i - 1] in index
    }


def refine_uncertain(accepted: Mapping, uncertain: set[int], predictions: Predictions) -> Mapping:
    """Require a strict majority of the original eight votes, including abstentions."""
    remaining = {
        name: {i: j for i, j in mapping.items() if i in uncertain}
        for name, mapping in predictions.items()
    }
    winners = aggregate_votes(remaining, threshold=5).mapping
    reserved = set(accepted.values())
    return {i: j for i, j in winners.items() if j not in reserved}


def recover_consensus(
    accepted: Mapping, uncertain: set[int], votes: Votes, minimum_votes: int = 4
) -> Mapping:
    """Four votes with four abstentions are stronger evidence than a 4–4 tie."""
    reserved = set(accepted.values())
    proposals = {}
    for i in sorted(uncertain):
        if len(votes[i]) == 1:
            j, support = next(iter(votes[i].items()))
            if support >= minimum_votes and j not in reserved:
                proposals[i] = j
    return unique_claims(proposals)
