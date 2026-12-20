"""Coarse-to-fine line tracking. Only the last pass may reuse a destination."""

from .diff_engine import DiffResult, complete_result, validate_result
from .line_judges import line_judges
from .matching import blocks, candidates, context, similarity
from .matching.candidates import Mapping, Predictions
from .token_judges import token_judges


class CoarseToFineEngine:
    """Use confident line matches as anchors for progressively finer comparisons."""

    allow_consolidation = True

    def __init__(self):
        self.line_judges = line_judges()
        self.token_judges = token_judges()

    def collect_line_predictions(self, old_lines: list[str], new_lines: list[str]) -> Predictions:
        return {judge.name: judge.predict(old_lines, new_lines) for judge in self.line_judges}

    def collect_token_predictions(self, old_lines: list[str], new_lines: list[str]) -> Predictions:
        return {judge.name: judge.predict(old_lines, new_lines) for judge in self.token_judges}

    def confidence_gate(
        self, old_lines: list[str], new_lines: list[str], predictions: Predictions
    ) -> tuple[Mapping, set[int]]:
        return candidates.confidence_gate(old_lines, new_lines, predictions, len(self.line_judges))

    def diff(self, old_lines: list[str], new_lines: list[str]) -> DiffResult:
        lines = self.collect_line_predictions(old_lines, new_lines)
        accepted, remaining = self.confidence_gate(old_lines, new_lines, lines)

        def accept(matches: Mapping) -> None:
            accepted.update(matches)
            remaining.difference_update(matches)

        # An exact moved line is stronger evidence than an approximate token match.
        accept(candidates.recover_exact_matches(old_lines, new_lines, accepted, remaining))
        if remaining:
            # Tokenize whole files, but only vote on unresolved sources.
            predictions = {**lines, **self.collect_token_predictions(old_lines, new_lines)}
            votes = candidates.aggregate_candidates(predictions, len(old_lines))
            accept(candidates.refine_uncertain(accepted, remaining, predictions))
            accept(context.recover_duplicates(old_lines, new_lines, accepted, remaining))
            accept(candidates.recover_consensus(accepted, remaining, votes))
            accept(similarity.recover_voting_ties(old_lines, new_lines, accepted, remaining, votes))

            # A recovered edit can supply the missing context for a repeated brace.
            accept(context.recover_modified_lines(old_lines, new_lines, accepted, remaining))
            accept(context.recover_duplicates(old_lines, new_lines, accepted, remaining))

            # First recover a block, then use it to locate the header above it.
            accept(
                blocks.recover_consistent_blocks(old_lines, new_lines, accepted, remaining, votes)
            )
            accept(
                blocks.recover_identifier_transformations(old_lines, new_lines, accepted, remaining)
            )

        if remaining:
            accept(blocks.recover_consolidated_lines(old_lines, new_lines, accepted))

        result = complete_result(accepted, old_lines, new_lines)
        validate_result(
            result,
            len(old_lines),
            len(new_lines),
            allow_consolidation=True,
            old_lines=old_lines,
            new_lines=new_lines,
        )
        return result
