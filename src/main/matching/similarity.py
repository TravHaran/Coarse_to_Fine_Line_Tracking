"""Use both characters and tokens when judging edited lines."""

from difflib import SequenceMatcher
from typing import NamedTuple

from ..tokenization import tokenize_line
from .candidates import Mapping, Votes, unique_claims


class Similarity(NamedTuple):
    character: float
    token: float

    @property
    def mean(self) -> float:
        return (self.character + self.token) / 2


def similarity(left: str, right: str) -> Similarity:
    return Similarity(
        SequenceMatcher(None, left, right, autojunk=False).ratio(),
        SequenceMatcher(None, tokenize_line(left), tokenize_line(right), autojunk=False).ratio(),
    )


def best_edit(
    text: str,
    candidates: list[int],
    new: list[str],
    *,
    require_both: bool = False,
    minimum_similarity: float = 0.60,
    minimum_margin: float = 0.10,
) -> int | None:
    """A voting tie needs agreement on both measures as well as a clear lead."""
    ranked = [(j, similarity(text, new[j - 1])) for j in candidates]
    if not ranked:
        return None
    ranked.sort(key=lambda pair: pair[1].mean, reverse=True)
    winner, best = ranked[0]
    if best.mean < minimum_similarity:
        return None
    if len(ranked) > 1 and best.mean - ranked[1][1].mean < minimum_margin:
        return None
    if require_both and any(
        best.character <= s.character or best.token <= s.token for _, s in ranked[1:]
    ):
        return None
    return winner


def recover_voting_ties(
    old: list[str], new: list[str], accepted: Mapping, uncertain: set[int], votes: Votes
) -> Mapping:
    reserved = set(accepted.values())
    proposals = {}
    for i in uncertain:
        if sorted(votes[i].values()) == [4, 4]:
            winner = best_edit(old[i - 1], list(votes[i]), new, require_both=True)
            if winner is not None and winner not in reserved:
                proposals[i] = winner
    return unique_claims(proposals)
