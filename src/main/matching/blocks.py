"""Recover edited runs, changed identifier spelling and exact line joins."""

import re
from collections import Counter

from ..tokenization import tokenize_line
from .candidates import Mapping, Votes, unique_claims
from .similarity import similarity


def recover_consistent_blocks(
    old: list[str],
    new: list[str],
    accepted: Mapping,
    uncertain: set[int],
    votes: Votes,
    minimum_length: int = 3,
    minimum_similarity: float = 0.60,
) -> Mapping:
    """Accept consecutive proposals only when the entire run is similar enough."""
    reserved = set(accepted.values())
    proposals = {}
    for i in uncertain:
        leaders = votes[i].most_common(2)
        if not leaders:
            continue
        j, support = leaders[0]
        if support < 4 or j in reserved or (len(leaders) > 1 and leaders[1][1] == support):
            continue
        proposals[i] = j

    recovered = {}
    for i, j in proposals.items():
        if proposals.get(i - 1) == j - 1:
            continue  # Only start at the first line of a run.
        size = 1
        while proposals.get(i + size) == j + size:
            size += 1
        if size < minimum_length:
            continue
        total = sum(similarity(old[i + k - 1], new[j + k - 1]).mean for k in range(size))
        if total / size >= minimum_similarity:
            recovered.update({i + k: j + k for k in range(size)})
    return unique_claims(recovered)


def extract_identifiers(line: str, minimum_length: int = 6) -> set[str]:
    return {
        name.lower()
        for name in re.findall(r"[a-zA-Z_][a-zA-Z_0-9]*", line)
        if len(name.replace("_", "")) >= minimum_length
    }


def has_identifier_transformation(left: str, right: str) -> bool:
    names = extract_identifiers(right)
    return any(
        a != b and a.replace("_", "") == b.replace("_", "")
        for a in extract_identifiers(left)
        for b in names
    )


def recover_identifier_transformations(
    old: list[str], new: list[str], accepted: Mapping, uncertain: set[int]
) -> Mapping:
    """Require two consecutive anchors below a candidate header."""
    reserved = set(accepted.values())
    recovered = {}
    for i in uncertain:
        if i + 1 not in accepted:
            continue
        j = accepted[i + 1] - 1
        if accepted.get(i + 2) != j + 2 or not 1 <= j <= len(new) or j in reserved:
            continue
        if has_identifier_transformation(old[i - 1], new[j - 1]):
            recovered[i] = j
    return recovered


def _matching_spans(
    tokens: list[list[str]], anchor: int, target: tuple[str, ...], accepted: Mapping
):
    """Yield contiguous spans containing exactly one anchor and no empty lines."""
    for start in range(anchor, 0, -1):
        if not tokens[start - 1] or (start != anchor and start in accepted):
            break
        combined = []
        for end in range(start, len(tokens) + 1):
            if not tokens[end - 1] or (end != anchor and end in accepted):
                break
            combined.extend(tokens[end - 1])
            if len(combined) >= len(target):
                if end >= anchor and end > start and tuple(combined) == target:
                    yield range(start, end + 1)
                # Earlier starts can only add tokens before this anchor.
                if end <= anchor:
                    return
                break


def recover_consolidated_lines(
    old_lines: list[str], new_lines: list[str], accepted: Mapping, minimum_tokens: int = 6
) -> Mapping:
    """Allow a shared target only for an unambiguous exact join around an anchor."""
    old_tokens = [tokenize_line(line) for line in old_lines]
    new_tokens = [tuple(tokenize_line(line)) for line in new_lines]
    frequency = Counter(new_tokens)
    proposals = {}
    for anchor, j in accepted.items():
        target = new_tokens[j - 1]
        if len(target) < minimum_tokens or frequency[target] != 1:
            continue
        spans = list(_matching_spans(old_tokens, anchor, target, accepted))
        if len(spans) == 1:
            proposals[j] = spans[0]

    claims = Counter(i for span in proposals.values() for i in span)
    recovered = {}
    for j, span in proposals.items():
        if all(claims[i] == 1 for i in span):
            recovered.update({i: j for i in span if i not in accepted})
    return recovered
