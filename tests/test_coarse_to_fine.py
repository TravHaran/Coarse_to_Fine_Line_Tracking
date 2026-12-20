"""Regression cases for the order and boundaries of the matching passes."""

import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from src.main.coarse_to_fine import CoarseToFineEngine
from src.main.combined_benchmark import instructor_pairs, score_pair
from src.main.dataset_loader import load_dataset
from src.main.matching import blocks, candidates, context, similarity


class MatchingTests(unittest.TestCase):
    def test_gate_rejects_nonunique_text_and_competing_claims(self):
        predictions = {name: {1: 1, 2: 2, 3: 3} for name in "abcd"}
        predictions["a"][4] = 1
        lines = ["unique", "}", "}", "other"]
        self.assertEqual(
            candidates.confidence_gate(lines, lines, predictions, 4), ({}, {1, 2, 3, 4})
        )

    def test_majority_requires_five_of_eight_votes(self):
        votes = {
            1: Counter({3: 5, 4: 3}),
            2: Counter({5: 4}),
            3: Counter({6: 4, 7: 4}),
            4: Counter(),
        }
        self.assertEqual(candidates.refine_uncertain({}, set(votes), votes), {1: 3})

    def test_majority_resolves_target_conflicts_by_support(self):
        votes = {
            1: Counter({3: 5}),
            2: Counter({3: 6}),
            3: Counter({4: 6}),
            4: Counter({4: 6}),
            5: Counter({5: 8}),  # Reserved destination.
            6: Counter({6: 8}),  # Already resolved source.
        }
        self.assertEqual(candidates.refine_uncertain({6: 5}, {1, 2, 3, 4, 5}, votes), {2: 3})

    def test_four_votes_need_unanimous_active_judges(self):
        votes = {1: Counter({3: 4}), 2: Counter({4: 4, 5: 4}), 3: Counter({6: 3})}
        self.assertEqual(candidates.recover_consensus({}, set(votes), votes), {1: 3})

    def test_conflicting_consensus_does_not_force_a_match(self):
        votes = {1: Counter({3: 4}), 2: Counter({3: 4})}
        self.assertEqual(candidates.recover_consensus({}, set(votes), votes), {})

    def test_tie_requires_clear_preference_on_both_metrics(self):
        self.assertEqual(
            similarity.recover_voting_ties(
                ["m = min(c,m);"], ["if(c < m){", "m = c;"], {}, {1}, {1: Counter({1: 4, 2: 4})}
            ),
            {1: 2},
        )
        self.assertIsNone(similarity.best_edit("x", [1, 2], ["x", "x"], require_both=True))

    def test_new_anchor_enables_brace_recovery(self):
        old = ["increment() {", "count++;", "}"]
        new = ["start"] + [old[0], "count += 1;", "}"]
        matches = {1: 2}
        self.assertEqual(context.recover_duplicates(old, new, matches, {2, 3}), {})
        matches.update(context.recover_modified_lines(old, new, matches, {2, 3}))
        self.assertEqual(matches, {1: 2, 2: 3})
        self.assertEqual(context.recover_duplicates(old, new, matches, {3}), {3: 4})

    def test_block_needs_three_consecutive_proposals(self):
        old = ["read(x)", "check(x)", "save(x)"]
        new = ["start"] + old
        votes = {i: Counter({i + 1: 4}) for i in range(1, 4)}
        self.assertEqual(blocks.recover_consistent_blocks(old, new, {}, {1, 2}, votes), {})
        self.assertEqual(
            blocks.recover_consistent_blocks(old, new, {}, {1, 2, 3}, votes), {1: 2, 2: 3, 3: 4}
        )

    def test_header_requires_two_following_anchors(self):
        old = ["MethodInvocation", "a", "b"]
        new = ["case METHOD_INVOCATION:", "a", "b"]
        self.assertEqual(blocks.recover_identifier_transformations(old, new, {2: 2}, {1}), {})
        self.assertEqual(
            blocks.recover_identifier_transformations(old, new, {2: 2, 3: 3}, {1}), {1: 1}
        )

    def test_join_needs_unique_target_and_an_anchor(self):
        old = ["calculate(", "price,", "tax);"]
        new = ["calculate(price,tax);"]
        self.assertEqual(blocks.recover_consolidated_lines(old, new, {}), {})
        self.assertEqual(blocks.recover_consolidated_lines(old, new * 2, {2: 1}), {})
        self.assertEqual(blocks.recover_consolidated_lines(old, new, {2: 1}), {1: 1, 3: 1})


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.engine = CoarseToFineEngine()

    def test_skip_tokens_when_all_lines_are_resolved(self):
        with patch.object(self.engine, "collect_token_predictions") as tokens:
            self.assertEqual(self.engine.diff(["a", "b"], ["b", "a"]), ({1: 2, 2: 1}, [], []))
            tokens.assert_not_called()

    def test_empty_files_and_deletions(self):
        self.assertEqual(self.engine.diff([], []), ({}, [], []))
        self.assertEqual(self.engine.diff(["removed"], []), ({}, [1], []))
        self.assertEqual(self.engine.diff([], ["added"]), ({}, [], [1]))

    def test_double_cache_consolidation(self):
        pair = next(
            pair
            for pair, _ in instructor_pairs(Path("eval_dataset/eclipseTest"))
            if pair.name.startswith("DoubleCache ")
        )
        rows = list(score_pair(self.engine, pair))
        self.assertEqual(len(rows), 12)
        self.assertTrue(all(expected == actual for _, expected, actual, _ in rows))

    def test_group_benchmark(self):
        rows = [
            row
            for pair in load_dataset("dataset/mappings")
            for row in score_pair(self.engine, pair)
        ]
        self.assertEqual(len(rows), 77)
        self.assertGreaterEqual(sum(status == "correct" for *_, status in rows), 75)


class CommandTests(unittest.TestCase):
    def test_root_command_tracks_counter(self):
        import subprocess
        import sys

        result = subprocess.run(
            [
                sys.executable,
                "main.py",
                "dataset/original/counter_v1.java",
                "dataset/modified/counter_v2.java",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        lines = result.stdout.splitlines()
        self.assertEqual(len(lines), 13)
        self.assertEqual(lines[7].split(), ["7", "11"])
        self.assertEqual(lines[8].split(), ["8", "12"])
