"""Use accepted neighbors to disambiguate duplicates and locate edited lines."""

from collections import Counter, defaultdict

from .candidates import Mapping, unique_claims
from .similarity import best_edit


def context_score(i: int, j: int, accepted: Mapping) -> int:
    """Immediate neighbors count twice, second neighbors once."""
    return sum(
        weight
        for offset, weight in ((-2, 1), (-1, 2), (1, 2), (2, 1))
        if accepted.get(i + offset) == j + offset
    )


def unique_best(candidates: list[tuple[int, int]], minimum_score: int = 2) -> int | None:
    ranked = sorted(candidates, key=lambda pair: pair[1], reverse=True)
    if not ranked or ranked[0][1] < minimum_score:
        return None
    if len(ranked) > 1 and ranked[0][1] == ranked[1][1]:
        return None
    return ranked[0][0]


def recover_duplicates(
    old: list[str], new: list[str], accepted: Mapping, uncertain: set[int]
) -> Mapping:
    """Repeated text must be the unique best match in both directions."""
    reserved = set(accepted.values())
    index = defaultdict(list)
    for j, text in enumerate(new, 1):
        if text.strip() and j not in reserved:
            index[text].append(j)
    forward, reverse = defaultdict(list), defaultdict(list)
    for i in uncertain:
        for j in index.get(old[i - 1], ()):
            score = context_score(i, j, accepted)
            forward[i].append((j, score))
            reverse[j].append((i, score))
    sources = {j: unique_best(options) for j, options in reverse.items()}
    matches = {}
    for i, options in forward.items():
        j = unique_best(options)
        if j is not None and sources[j] == i:
            matches[i] = j
    return matches


def generate_context_candidates(
    old_line: int, accepted: Mapping, reserved: set[int], num_new_lines: int, radius: int = 2
) -> Counter[int]:
    """An anchor a → b projects i to i + (b − a)."""
    candidates = Counter()
    for offset in range(-radius, radius + 1):
        neighbor = old_line + offset
        if offset and neighbor in accepted:
            j = accepted[neighbor] - offset
            if 1 <= j <= num_new_lines and j not in reserved:
                candidates[j] += 1
    return candidates


def recover_modified_lines(
    old: list[str], new: list[str], accepted: Mapping, uncertain: set[int]
) -> Mapping:
    reserved = set(accepted.values())
    proposals = {}
    for i in uncertain:
        text = old[i - 1]
        if not text.strip():
            continue
        nearby = generate_context_candidates(i, accepted, reserved, len(new))
        j = best_edit(text, [j for j in nearby if new[j - 1].strip()], new)
        # Identical text belongs to the mutual duplicate check.
        if j is not None and text != new[j - 1]:
            proposals[i] = j
    return unique_claims(proposals)
