from collections import Counter


def pick(scores):
    if not scores:
        return None
    best = max(scores.values())
    wins = [r for r, v in scores.items() if abs(v - best) < 1e-9]
    return wins[0] if len(wins) == 1 else None


def vote(e):
    runs = []
    for i in sorted(e["seeds"]):
        if not runs or i != runs[-1][-1] + 1:
            runs.append([])
        runs[-1].append(i)
    cs = e["candidates"]
    owners = {i: r for r, c in cs.items() for i, d, _ in c["hits"] if d == 0}
    votes = Counter()
    for run in runs:
        winner = pick(Counter(owners[i] for i in run if i in owners))
        if winner:
            votes[winner] += 1
    counts = {r: Counter(d for _, d, _ in c["hits"]) for r, c in cs.items()}
    weighted = pick({r: sum(v * 2**-d for d, v in ct.items()) for r, ct in counts.items()})
    return pick(votes) or weighted
