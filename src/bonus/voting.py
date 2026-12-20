"""Give each contiguous pre-fix region one vote, regardless of its length."""
from collections import Counter


def pick(scores):
    """Return the unique winner, or abstain on an empty ballot or tie."""
    if not scores:
        return None
    best = max(scores.values())
    winners = [commit for commit, value in scores.items() if abs(value - best) < 1e-9]
    return winners[0] if len(winners) == 1 else None


def vote(evidence):
    regions = []
    for line in sorted(evidence["seeds"]):
        if not regions or line != regions[-1][-1] + 1:
            regions.append([])
        regions[-1].append(line)

    owners = {}
    weighted = Counter()
    for commit, candidate in evidence["candidates"].items():
        for line, distance, _ in candidate["hits"]:
            if distance == 0:
                owners[line] = commit
            weighted[commit] += 2 ** -distance

    votes = Counter()
    for region in regions:
        winner = pick(Counter(owners[line] for line in region if line in owners))
        if winner:
            votes[winner] += 1
    return pick(votes) or pick(weighted)
