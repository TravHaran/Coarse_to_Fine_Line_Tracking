"""Order-independent exact-line recovery for moved lines and blocks."""

from __future__ import annotations

from collections import Counter, defaultdict

from .normalize import normalize_line


def detect_moved_lines(
    old_lines: list[str],
    new_lines: list[str],
    mapping: dict[int, int],
) -> dict[int, int]:
    """Supplement a judge mapping with safe exact matches outside its hunks.

    Unique normalized unmatched lines are paired regardless of order. When a
    line occurs more than once, matching neighboring content (and already
    accepted neighboring mappings) is used as context. Ties and context-free
    duplicate lines remain unresolved rather than receiving positional guesses.
    """
    normalized_old = [normalize_line(line) for line in old_lines]
    normalized_new = [normalize_line(line) for line in new_lines]
    old_frequency = Counter(normalized_old)
    new_frequency = Counter(normalized_new)
    recovered = dict(mapping)
    if len(recovered) != len(set(recovered)) or len(recovered.values()) != len(
        set(recovered.values())
    ):
        raise ValueError("Input mapping must be one-to-one")
    if any(not 1 <= old <= len(old_lines) for old in recovered):
        raise ValueError("Input mapping contains an out-of-range old line")
    if any(not 1 <= new <= len(new_lines) for new in recovered.values()):
        raise ValueError("Input mapping contains an out-of-range new line")

    # First recover content unique on both currently-unmatched sides.
    changed = True
    while changed:
        changed = False
        unmatched_old_by_content: dict[str, list[int]] = defaultdict(list)
        unmatched_new_by_content: dict[str, list[int]] = defaultdict(list)
        used_old = set(recovered)
        used_new = set(recovered.values())
        for number, content in enumerate(normalized_old, start=1):
            if content and number not in used_old:
                unmatched_old_by_content[content].append(number)
        for number, content in enumerate(normalized_new, start=1):
            if content and number not in used_new:
                unmatched_new_by_content[content].append(number)

        for content in unmatched_old_by_content.keys() & unmatched_new_by_content.keys():
            old_candidates = unmatched_old_by_content[content]
            new_candidates = unmatched_new_by_content[content]
            if len(old_candidates) == len(new_candidates) == 1:
                recovered[old_candidates[0]] = new_candidates[0]
                changed = True

        if changed:
            continue

        # For duplicate text, require a unique mutual best context score.
        used_old = set(recovered)
        used_new = set(recovered.values())
        old_candidates = [
            n for n, text in enumerate(normalized_old, start=1) if text and n not in used_old
        ]
        new_candidates = [
            n for n, text in enumerate(normalized_new, start=1) if text and n not in used_new
        ]
        scores: dict[tuple[int, int], int] = {}
        for old_number in old_candidates:
            for new_number in new_candidates:
                if normalized_old[old_number - 1] != normalized_new[new_number - 1]:
                    continue
                score = _context_score(
                    old_number,
                    new_number,
                    normalized_old,
                    normalized_new,
                    recovered,
                    old_frequency,
                    new_frequency,
                )
                if score > 0:
                    scores[(old_number, new_number)] = score

        old_best = _unique_mutual_best(scores, old_candidates, new_candidates)
        for old_number, new_number in old_best.items():
            if old_number not in recovered and new_number not in recovered.values():
                recovered[old_number] = new_number
                changed = True

    return dict(sorted(recovered.items()))


def _context_score(
    old_number: int,
    new_number: int,
    old_lines: list[str],
    new_lines: list[str],
    mapping: dict[int, int],
    old_frequency: Counter[str],
    new_frequency: Counter[str],
) -> int:
    score = 0
    for distance in (1, 2):
        for direction in (-1, 1):
            old_neighbor = old_number + direction * distance
            new_neighbor = new_number + direction * distance
            if not (1 <= old_neighbor <= len(old_lines) and 1 <= new_neighbor <= len(new_lines)):
                continue
            mapped_neighbor = mapping.get(old_neighbor)
            if mapped_neighbor == new_neighbor:
                score += 4 if distance == 1 else 2
            elif (
                old_lines[old_neighbor - 1]
                and old_lines[old_neighbor - 1] == new_lines[new_neighbor - 1]
                and old_frequency[old_lines[old_neighbor - 1]] == 1
                and new_frequency[new_lines[new_neighbor - 1]] == 1
            ):
                score += 2 if distance == 1 else 1
    return score


def _unique_mutual_best(
    scores: dict[tuple[int, int], int],
    old_candidates: list[int],
    new_candidates: list[int],
) -> dict[int, int]:
    def select(candidates: list[tuple[int, int]]) -> int | None:
        if not candidates:
            return None
        candidates.sort(key=lambda item: (-item[1], item[0]))
        if len(candidates) > 1 and candidates[0][1] == candidates[1][1]:
            return None
        return candidates[0][0]

    old_best: dict[int, int] = {}
    for old_number in old_candidates:
        chosen = select(
            [
                (new_number, score)
                for (candidate_old, new_number), score in scores.items()
                if candidate_old == old_number
            ]
        )
        if chosen is not None:
            old_best[old_number] = chosen

    new_best: dict[int, int] = {}
    for new_number in new_candidates:
        chosen = select(
            [
                (old_number, score)
                for (old_number, candidate_new), score in scores.items()
                if candidate_new == new_number
            ]
        )
        if chosen is not None:
            new_best[new_number] = chosen

    return {
        old_number: new_number
        for old_number, new_number in old_best.items()
        if new_best.get(new_number) == old_number
    }
