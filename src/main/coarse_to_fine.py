from .line_judges import line_judges
from .token_judges import token_judges
from .voting import aggregate_votes
from .diff_engine import DiffResult, validate_result
from collections import Counter, defaultdict

from difflib import SequenceMatcher
from .token_judges import tokenize_line
import re


class CoarseToFineEngine:

    def __init__(self):
        self.line_judges = line_judges()
        self.token_judges = token_judges()
    
    def collect_token_predictions(
        self,
        old_lines: list[str],
        new_lines: list[str]
    ) -> dict[str, dict[int, int]]:

        predictions = {}

        for judge in self.token_judges:
            predictions[judge.name] = judge.predict(
                old_lines, new_lines
            )

        return predictions
    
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
    
    def refine_uncertain(
        self,
        accepted: dict[int, int],
        uncertain: set[int],
        line_predictions: dict[str, dict[int, int]],
        token_predictions: dict[str, dict[int, int]]
    ) -> dict[int, int]:

        all_predictions = {
            **line_predictions,
            **token_predictions
        }

        filtered_predictions = {}

        for judge_name, mapping in all_predictions.items():

            filtered_predictions[judge_name] = {
                old_line: new_line
                for old_line, new_line in mapping.items()
                if old_line in uncertain
            }

        voting_result = aggregate_votes(
            filtered_predictions,
            threshold=5
        )

        reserved = set(accepted.values())

        refined = {
            old_line: new_line
            for old_line, new_line
            in voting_result.mapping.items()
            if new_line not in reserved
        }

        return refined
    
    def recover_exact_matches(
        self,
        old_lines: list[str],
        new_lines: list[str],
        accepted: dict[int, int],
        uncertain: set[int]
    ) -> dict[int, int]:

        old_frequency = Counter(old_lines)
        new_frequency = Counter(new_lines)

        reserved = set(accepted.values())

        # Index unique, unclaimed new lines
        new_index = {
            content: line_number
            for line_number, content in enumerate(new_lines, 1)
            if content.strip()
            and new_frequency[content] == 1
            and line_number not in reserved
        }

        recovered = {}

        for old_line in uncertain:

            content = old_lines[old_line - 1]

            if old_frequency[content] != 1:
                continue

            if content in new_index:
                recovered[old_line] = new_index[content]

        return recovered
    
    
    def context_score(
        self,
        old_line: int,
        new_line: int,
        accepted: dict[int, int]
    ) -> int:

        score = 0

        for offset in [-2, -1, 1, 2]:

            old_neighbor = old_line + offset
            new_neighbor = new_line + offset

            if accepted.get(old_neighbor) == new_neighbor:

                if abs(offset) == 1:
                    score += 2
                else:
                    score += 1

        return score
    
    def generate_duplicate_candidates(
        self,
        old_lines: list[str],
        new_lines: list[str],
        accepted: dict[int, int],
        uncertain: set[int]
    ) -> dict[tuple[int, int], int]:

        reserved = set(accepted.values())
        new_index = defaultdict(list)

        # Index all available new lines by content
        for line_number, content in enumerate(new_lines, 1):

            if line_number not in reserved and content.strip():
                new_index[content].append(line_number)

        scores = {}

        # Evaluate context for identical candidates
        for old_line in uncertain:

            content = old_lines[old_line - 1]

            for new_line in new_index.get(content, []):

                score = self.context_score(
                    old_line,
                    new_line,
                    accepted
                )

                scores[(old_line, new_line)] = score

        return scores
    
    def unique_best(
        self,
        candidates: list[tuple[int, int]],
        minimum_score: int = 2
    ) -> int | None:

        if not candidates:
            return None

        ranked = sorted(
            candidates,
            key=lambda item: item[1],
            reverse=True
        )

        best_line, best_score = ranked[0]

        if best_score < minimum_score:
            return None

        if len(ranked) > 1:
            if ranked[1][1] == best_score:
                return None

        return best_line
    
    def mutual_best_matches(
        self,
        scores: dict[tuple[int, int], int]
    ) -> dict[int, int]:

        forward = defaultdict(list)
        reverse = defaultdict(list)

        for (old_line, new_line), score in scores.items():

            forward[old_line].append((new_line, score))
            reverse[new_line].append((old_line, score))

        best_new = {
            old_line: self.unique_best(candidates)
            for old_line, candidates in forward.items()
        }

        best_old = {
            new_line: self.unique_best(candidates)
            for new_line, candidates in reverse.items()
        }

        recovered = {}

        for old_line, new_line in best_new.items():

            if new_line is None:
                continue

            if best_old.get(new_line) == old_line:
                recovered[old_line] = new_line

        return recovered

    def recover_consensus(
        self,
        accepted: dict[int, int],
        uncertain: set[int],
        line_predictions: dict[str, dict[int, int]],
        token_predictions: dict[str, dict[int, int]],
        minimum_votes: int = 4
    ) -> dict[int, int]:

        all_predictions = {
            **line_predictions,
            **token_predictions
        }

        reserved = set(accepted.values())
        proposed = {}

        for old_line in sorted(uncertain):

            votes = Counter()

            for mapping in all_predictions.values():

                candidate = mapping.get(old_line)

                if candidate is not None:
                    votes[candidate] += 1

            # Require unanimous agreement among active judges
            if len(votes) != 1:
                continue

            new_line, support = votes.most_common(1)[0]

            # Require sufficient supporting evidence
            if support < minimum_votes:
                continue

            # Preserve previously accepted mappings
            if new_line in reserved:
                continue

            proposed[old_line] = new_line

        # Reject competing destination claims
        destination_counts = Counter(proposed.values())

        recovered = {
            old_line: new_line
            for old_line, new_line in proposed.items()
            if destination_counts[new_line] == 1
        }

        return recovered
    
    def character_similarity(
        self,
        old_line: str,
        new_line: str
    ) -> float:

        return SequenceMatcher(
            None,
            old_line,
            new_line,
            autojunk=False
        ).ratio()

    def token_similarity(
        self,
        old_line: str,
        new_line: str
    ) -> float:

        old_tokens = tokenize_line(old_line)
        new_tokens = tokenize_line(new_line)

        return SequenceMatcher(
            None,
            old_tokens,
            new_tokens,
            autojunk=False
        ).ratio()

    def combined_similarity(
        self,
        old_line: str,
        new_line: str
    ) -> float:

        character = self.character_similarity(
            old_line, new_line
        )

        token = self.token_similarity(
            old_line, new_line
        )

        return (character + token) / 2

    def resolve_similarity_tie(
        self,
        old_line: str,
        candidates: list[int],
        new_lines: list[str],
        minimum_similarity: float = 0.60,
        minimum_margin: float = 0.10
    ) -> int | None:

        if len(candidates) < 2:
            return None

        scores = []

        for candidate in candidates:

            content = new_lines[candidate - 1]

            character = self.character_similarity(
                old_line, content
            )

            token = self.token_similarity(
                old_line, content
            )

            combined = (character + token) / 2

            scores.append(
                (candidate, combined, character, token)
            )

        scores.sort(
            key=lambda item: item[1],
            reverse=True
        )

        best = scores[0]
        second = scores[1]

        # Require sufficient similarity
        if best[1] < minimum_similarity:
            return None

        # Require sufficient separation
        if best[1] - second[1] < minimum_margin:
            return None

        # Require both metrics to favor the winner
        for competitor in scores[1:]:

            if best[2] <= competitor[2]:
                return None

            if best[3] <= competitor[3]:
                return None

        return best[0]

    def recover_voting_ties(
        self,
        old_lines: list[str],
        new_lines: list[str],
        accepted: dict[int, int],
        uncertain: set[int],
        line_predictions: dict[str, dict[int, int]],
        token_predictions: dict[str, dict[int, int]]
    ) -> dict[int, int]:

        all_predictions = {
            **line_predictions,
            **token_predictions
        }

        reserved = set(accepted.values())

        proposed = {}

        for old_line in uncertain:

            votes = Counter()

            for mapping in all_predictions.values():

                candidate = mapping.get(old_line)

                if candidate is not None:
                    votes[candidate] += 1

            # Require exactly two competing candidates
            if len(votes) != 2:
                continue

            # Require a 4-4 voting tie
            if sorted(votes.values()) != [4, 4]:
                continue

            candidates = list(votes.keys())

            # Rank candidates using content similarity
            winner = self.resolve_similarity_tie(
                old_lines[old_line - 1],
                candidates,
                new_lines
            )

            if winner is None:
                continue

            # Preserve previously accepted mappings
            if winner in reserved:
                continue

            proposed[old_line] = winner

        # Prevent multiple old lines claiming one destination
        destination_counts = Counter(proposed.values())

        recovered = {
            old_line: new_line
            for old_line, new_line in proposed.items()
            if destination_counts[new_line] == 1
        }

        return recovered

    def generate_context_candidates(
        self,
        old_line: int,
        accepted: dict[int, int],
        reserved: set[int],
        num_new_lines: int,
        radius: int = 2
    ) -> Counter:

        candidates = Counter()

        for offset in range(-radius, radius + 1):

            if offset == 0:
                continue

            neighbor = old_line + offset

            # Only use previously accepted anchors
            if neighbor not in accepted:
                continue

            mapped_neighbor = accepted[neighbor]

            # Calculate the anchor's displacement
            displacement = mapped_neighbor - neighbor

            # Project the unresolved line
            candidate = old_line + displacement

            # Check destination boundaries
            if candidate < 1 or candidate > num_new_lines:
                continue

            # Preserve existing mappings
            if candidate in reserved:
                continue

            candidates[candidate] += 1

        return candidates

    def recover_modified_lines(
        self,
        old_lines: list[str],
        new_lines: list[str],
        accepted: dict[int, int],
        uncertain: set[int],
        minimum_similarity: float = 0.60,
        minimum_margin: float = 0.10
    ) -> dict[int, int]:

        reserved = set(accepted.values())

        proposed = {}

        for old_line in uncertain:

            old_content = old_lines[old_line - 1]

            if not old_content.strip():
                continue

            # Generate candidates using neighboring anchors
            candidates = self.generate_context_candidates(
                old_line,
                accepted,
                reserved,
                len(new_lines)
            )

            if not candidates:
                continue

            scores = []

            for candidate in candidates:

                new_content = new_lines[candidate - 1]

                if not new_content.strip():
                    continue

                similarity = self.combined_similarity(
                    old_content,
                    new_content
                )

                scores.append((candidate, similarity))

            if not scores:
                continue

            # Rank candidates by content similarity
            scores.sort(
                key=lambda item: item[1],
                reverse=True
            )

            best_line, best_score = scores[0]

            # Leave identical content for duplicate recovery
            if old_content == new_lines[best_line - 1]:
                continue

            # Require sufficient content similarity
            if best_score < minimum_similarity:
                continue

            # Reject ambiguous matches
            if len(scores) > 1:

                second_score = scores[1][1]

                if best_score - second_score < minimum_margin:
                    continue

            proposed[old_line] = best_line

        # Preserve one-to-one correspondence
        destination_counts = Counter(proposed.values())

        recovered = {
            old_line: new_line
            for old_line, new_line in proposed.items()
            if destination_counts[new_line] == 1
        }

        return recovered

    def generate_block_candidates(
        self,
        accepted: dict[int, int],
        uncertain: set[int],
        line_predictions: dict[str, dict[int, int]],
        token_predictions: dict[str, dict[int, int]],
        minimum_votes: int = 4
    ) -> dict[int, int]:

        all_predictions = {
            **line_predictions,
            **token_predictions
        }

        reserved = set(accepted.values())

        proposals = {}

        for old_line in uncertain:

            votes = Counter()

            for mapping in all_predictions.values():

                if old_line in mapping:
                    votes[mapping[old_line]] += 1

            if not votes:
                continue

            candidate, support = votes.most_common(1)[0]

            # Require sufficient evidence
            if support < minimum_votes:
                continue

            # Reject tied candidates
            if list(votes.values()).count(support) > 1:
                continue

            # Preserve already accepted mappings
            if candidate in reserved:
                continue

            proposals[old_line] = candidate

        return proposals

    def recover_consistent_blocks(
        self,
        old_lines: list[str],
        new_lines: list[str],
        accepted: dict[int, int],
        uncertain: set[int],
        line_predictions: dict[str, dict[int, int]],
        token_predictions: dict[str, dict[int, int]],
        minimum_length: int = 3,
        minimum_similarity: float = 0.60
    ) -> dict[int, int]:

        proposals = self.generate_block_candidates(
            accepted,
            uncertain,
            line_predictions,
            token_predictions
        )

        recovered = {}

        for old_line, new_line in proposals.items():

            # Only examine the beginning of a block
            if proposals.get(old_line - 1) == new_line - 1:
                continue

            block_size = 1

            # Extend the block while displacement is constant
            while (
                proposals.get(old_line + block_size)
                == new_line + block_size
            ):
                block_size += 1

            # Ignore short blocks
            if block_size < minimum_length:
                continue

            similarities = []

            for offset in range(block_size):

                old_content = old_lines[old_line + offset - 1]
                new_content = new_lines[new_line + offset - 1]

                score = self.combined_similarity(
                    old_content,
                    new_content
                )

                similarities.append(score)

            average_similarity = (
                sum(similarities) / block_size
            )

            # Require sufficient collective similarity
            if average_similarity < minimum_similarity:
                continue

            for offset in range(block_size):

                recovered[old_line + offset] = (
                    new_line + offset
                )

        # Preserve one-to-one correspondence
        destination_counts = Counter(recovered.values())

        return {
            old_line: new_line
            for old_line, new_line in recovered.items()
            if destination_counts[new_line] == 1
        }

    def extract_identifiers(
        self,
        line: str,
        minimum_length: int = 6
    ) -> set[str]:

        identifiers = re.findall(
            r"[a-zA-Z_][a-zA-Z_0-9]*",
            line
        )

        return {
            identifier.lower()
            for identifier in identifiers
            if len(identifier.replace("_", "")) >= minimum_length
        }
        
    def has_identifier_transformation(
        self,
        old_line: str,
        new_line: str
    ) -> bool:

        old_identifiers = self.extract_identifiers(old_line)
        new_identifiers = self.extract_identifiers(new_line)

        for old_identifier in old_identifiers:

            for new_identifier in new_identifiers:

                # Require a spelling transformation
                if old_identifier == new_identifier:
                    continue

                old_normalized = old_identifier.replace("_", "")
                new_normalized = new_identifier.replace("_", "")

                if old_normalized == new_normalized:
                    return True

        return False

    def recover_identifier_transformations(
        self,
        old_lines: list[str],
        new_lines: list[str],
        accepted: dict[int, int],
        uncertain: set[int]
    ) -> dict[int, int]:

        reserved = set(accepted.values())

        recovered = {}

        for old_line in uncertain:

            # Require two consecutive neighboring anchors
            first_anchor = accepted.get(old_line + 1)
            second_anchor = accepted.get(old_line + 2)

            if first_anchor is None or second_anchor is None:
                continue

            # Predict destination using the first anchor
            candidate = first_anchor - 1

            # Verify consistent displacement
            if second_anchor != candidate + 2:
                continue

            # Validate destination
            if candidate < 1 or candidate > len(new_lines):
                continue

            if candidate in reserved:
                continue

            old_content = old_lines[old_line - 1]
            new_content = new_lines[candidate - 1]

            # Verify identifier transformation
            if self.has_identifier_transformation(
                old_content,
                new_content
            ):
                recovered[old_line] = candidate

        return recovered

    def recover_consolidated_lines(
        self,
        old_lines: list[str],
        new_lines: list[str],
        accepted: dict[int, int],
        minimum_tokens: int = 6
    ) -> dict[int, int]:

        # Tokenize original and modified lines
        old_tokens = [
            tokenize_line(line)
            for line in old_lines
        ]

        new_tokens = [
            tuple(tokenize_line(line))
            for line in new_lines
        ]

        # Count destination token sequence frequencies
        frequencies = Counter(new_tokens)

        proposals = {}

        for anchor, destination in accepted.items():

            target = new_tokens[destination - 1]

            # Require sufficient identifying information
            if len(target) < minimum_tokens:
                continue

            # Reject duplicate destination expressions
            if frequencies[target] != 1:
                continue

            matches = []

            # Search backwards for possible block starts
            for start in range(anchor, 0, -1):

                if not old_tokens[start - 1]:
                    break

                if start != anchor and start in accepted:
                    break

                accumulated = []

                # Expand forward from the proposed start
                for end in range(start, len(old_lines) + 1):

                    if not old_tokens[end - 1]:
                        break

                    if end != anchor and end in accepted:
                        break

                    accumulated.extend(old_tokens[end - 1])

                    # Stop once sufficient tokens are collected
                    if len(accumulated) >= len(target):

                        if (
                            end >= anchor
                            and end > start
                            and tuple(accumulated) == target
                        ):
                            matches.append(range(start, end + 1))

                        break

                # Further backward expansion cannot help
                if end < anchor:
                    break

                if end == anchor and len(accumulated) >= len(target):
                    break

            # Require exactly one matching block
            if len(matches) == 1:
                proposals[destination] = matches[0]

        # Detect overlapping proposed blocks
        claims = Counter(
            line
            for block in proposals.values()
            for line in block
        )

        recovered = {}

        for destination, block in proposals.items():

            if any(claims[line] > 1 for line in block):
                continue

            for line in block:

                if line not in accepted:
                    recovered[line] = destination

        return recovered


    def diff(
        self,
        old_lines: list[str],
        new_lines: list[str]
    ) -> DiffResult:

        # Stage 1: Line-level confidence gate
        line_predictions = self.collect_line_predictions(
            old_lines, new_lines
        )

        accepted, uncertain = self.confidence_gate(
            old_lines, new_lines, line_predictions
        )

        # Stage 2: Unique exact-match recovery
        recovered = self.recover_exact_matches(
            old_lines,
            new_lines,
            accepted,
            uncertain
        )

        accepted.update(recovered)
        uncertain.difference_update(recovered.keys())

        # Stage 3: Token-level refinement
        token_predictions = {}

        if uncertain:

            token_predictions = self.collect_token_predictions(
                old_lines, new_lines
            )

            refined = self.refine_uncertain(
                accepted,
                uncertain,
                line_predictions,
                token_predictions
            )

            accepted.update(refined)
            uncertain.difference_update(refined.keys())

        # Stage 4: Context-based duplicate recovery
        if uncertain:

            scores = self.generate_duplicate_candidates(
                old_lines,
                new_lines,
                accepted,
                uncertain
            )

            duplicates = self.mutual_best_matches(scores)

            accepted.update(duplicates)
            uncertain.difference_update(duplicates.keys())

        # Stage 5: Active-judge consensus recovery
        if uncertain:

            consensus = self.recover_consensus(
                accepted,
                uncertain,
                line_predictions,
                token_predictions
            )

            accepted.update(consensus)
            uncertain.difference_update(consensus.keys())

        # Stage 6: Similarity-based tie resolution
        if uncertain:

            ties = self.recover_voting_ties(
                old_lines,
                new_lines,
                accepted,
                uncertain,
                line_predictions,
                token_predictions
            )

            accepted.update(ties)
            uncertain.difference_update(ties.keys())

        # Stage 7: Context-guided modified-line recovery
        if uncertain:

            modified = self.recover_modified_lines(
                old_lines,
                new_lines,
                accepted,
                uncertain
            )

            accepted.update(modified)
            uncertain.difference_update(modified.keys())
        # Stage 8: Second contextual duplicate recovery pass
        if uncertain:

            scores = self.generate_duplicate_candidates(
                old_lines,
                new_lines,
                accepted,
                uncertain
            )

            duplicates = self.mutual_best_matches(scores)

            accepted.update(duplicates)
            uncertain.difference_update(duplicates.keys())
        
        # Stage 9: Block-consistency recovery
        if uncertain:

            blocks = self.recover_consistent_blocks(
                old_lines,
                new_lines,
                accepted,
                uncertain,
                line_predictions,
                token_predictions
            )

            accepted.update(blocks)
            uncertain.difference_update(blocks.keys())

        # Stage 10: Identifier transformation recovery
        if uncertain:

            identifiers = self.recover_identifier_transformations(
                old_lines,
                new_lines,
                accepted,
                uncertain
            )

            accepted.update(identifiers)
            uncertain.difference_update(identifiers.keys())

        # Stage 11: Many-to-one consolidation recovery
        if uncertain:

            consolidated = self.recover_consolidated_lines(
                old_lines,
                new_lines,
                accepted
            )

            accepted.update(consolidated)
            uncertain.difference_update(consolidated.keys())
    
        # Stage 12: Determine unmatched lines
        matched_new = set(accepted.values())

        unmatched_old = [
            line
            for line in range(1, len(old_lines) + 1)
            if line not in accepted
        ]

        unmatched_new = [
            line
            for line in range(1, len(new_lines) + 1)
            if line not in matched_new
        ]

        result = (
            accepted,
            unmatched_old,
            unmatched_new
        )

        validate_result(
            result,
            len(old_lines),
            len(new_lines),
            allow_consolidation=True,
            old_lines=old_lines,
            new_lines=new_lines
        )

        return result