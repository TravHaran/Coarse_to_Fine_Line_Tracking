from .line_judges import line_judges
from collections import Counter, defaultdict


class CoarseToFineEngine:

    def __init__(self):
        self.line_judges = line_judges()
    
    def collect_line_predictions(
        self,
        old_lines: list[str],
        new_lines: list[str]
    ) -> dict[str, dict[int, int]]:

        predictions = {}

        for judge in self.line_judges:
            predictions[judge.name] = judge.predict(
                old_lines, new_lines
            )

        return predictions
    
    def aggregate_candidates(
        self,
        predictions: dict[str, dict[int, int]],
        num_old_lines: int
    ) -> dict[int, Counter]:

        votes = {
            line: Counter()
            for line in range(1, num_old_lines + 1)
        }

        for judge_mapping in predictions.values():
            for old_line, new_line in judge_mapping.items():
                votes[old_line][new_line] += 1

        return votes
    
    def is_high_confidence(
        self,
        old_line: str,
        new_line: str,
        num_votes: int,
        old_frequency: Counter,
        new_frequency: Counter
    ) -> bool:

        unanimous = num_votes == len(self.line_judges)

        exact_match = old_line == new_line

        unique = (
            old_frequency[old_line] == 1
            and new_frequency[new_line] == 1
        )

        return unanimous and exact_match and unique
    
    def find_conflicting_destinations(
        self,
        votes: dict[int, Counter]
    ) -> set[int]:

        claims = defaultdict(set)

        for old_line, candidates in votes.items():
            for new_line in candidates:
                claims[new_line].add(old_line)

        conflicts = set()

        for new_line, old_lines in claims.items():
            if len(old_lines) > 1:
                conflicts.add(new_line)

        return conflicts
    
    def confidence_gate(
        self,
        old_lines: list[str],
        new_lines: list[str],
        predictions: dict[str, dict[int, int]]
    ) -> tuple[dict[int, int], set[int]]:

        votes = self.aggregate_candidates(
            predictions, len(old_lines)
        )

        old_frequency = Counter(old_lines)
        new_frequency = Counter(new_lines)

        conflicts = self.find_conflicting_destinations(
            votes
        )

        accepted = {}
        uncertain = set()

        for old_line, candidates in votes.items():

            if not candidates:
                uncertain.add(old_line)
                continue

            new_line, num_votes = candidates.most_common(1)[0]

            confident = self.is_high_confidence(
                old_lines[old_line - 1],
                new_lines[new_line - 1],
                num_votes,
                old_frequency,
                new_frequency
            )

            if confident and new_line not in conflicts:
                accepted[old_line] = new_line
            else:
                uncertain.add(old_line)

        return accepted, uncertain