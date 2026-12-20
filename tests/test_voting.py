import unittest

from src.main.ensemble import (
    EnsembleDiffEngine,
    four_line_judge_ensemble,
    four_token_judge_ensemble,
)
from src.main.voting import aggregate_votes, strict_majority_threshold


class TestVoting(unittest.TestCase):
    def test_strict_majority_threshold_scales_to_judge_count(self):
        self.assertEqual(strict_majority_threshold(8), 5)
        self.assertEqual(strict_majority_threshold(4), 3)

    def test_five_of_eight_accepts_and_reports_confidence(self):
        judges = {f"j{i}": ({1: 7} if i < 5 else {}) for i in range(8)}
        result = aggregate_votes(judges, old_line_count=1)
        self.assertEqual(result.mapping, {1: 7})
        record = result.records[1]
        self.assertEqual(record.votes_for_winner, 5)
        self.assertEqual(record.total_judges, 8)
        self.assertEqual(record.confidence, 5 / 8)
        self.assertEqual(record.status, "accepted")

    def test_four_votes_are_insufficient_with_abstentions(self):
        judges = {f"j{i}": ({1: 7} if i < 4 else {}) for i in range(8)}
        result = aggregate_votes(judges, old_line_count=1)
        self.assertEqual(result.mapping, {})
        self.assertEqual(result.records[1].status, "insufficient-votes")

    def test_tied_candidate_votes_do_not_break_by_line_order(self):
        judges = {
            "a": {1: 2},
            "b": {1: 2},
            "c": {1: 3},
            "d": {1: 3},
            "e": {},
            "f": {},
            "g": {},
            "h": {},
        }
        result = aggregate_votes(judges, old_line_count=1)
        self.assertEqual(result.mapping, {})
        self.assertIsNone(result.records[1].winner)
        self.assertEqual(result.records[1].status, "tied-candidates")

    def test_four_judge_ensemble_uses_three_vote_threshold(self):
        self.assertEqual(four_line_judge_ensemble().threshold, 3)
        self.assertEqual(four_token_judge_ensemble().threshold, 3)

    def test_final_mapping_is_one_to_one(self):
        judges = {f"j{i}": {1: 5} for i in range(8)}
        result = aggregate_votes(judges, old_line_count=2)
        self.assertLessEqual(len(result.mapping), 1)
        self.assertEqual(len(result.mapping), len(set(result.mapping.values())))
        self.assertEqual(
            {record.status for record in result.records.values()},
            {"insufficient-votes", "accepted"},
        )

    def test_strict_majority_target_conflict_tie_leaves_both_unresolved(self):
        judges = {
            "a": {1: 5, 2: 5},
            "b": {1: 5, 2: 5},
            "c": {1: 5, 2: 5},
            "d": {1: 5, 2: 5},
            "e": {1: 5, 2: 5},
            "f": {},
            "g": {},
            "h": {},
        }
        result = aggregate_votes(judges, old_line_count=2)
        self.assertEqual(result.mapping, {})
        self.assertEqual(result.records[1].status, "target-conflict")
        self.assertEqual(result.records[2].status, "target-conflict")

    def test_lower_threshold_collision_has_deterministic_resolution(self):
        judges = {
            "a": {1: 5},
            "b": {1: 5},
            "c": {2: 5},
            "d": {2: 5},
        }
        result = aggregate_votes(judges, old_line_count=2, threshold=2)
        self.assertEqual(result.mapping, {1: 5})
        self.assertEqual(result.records[2].status, "target-conflict")

    def test_abstentions_are_visible_in_per_judge_diagnostics(self):
        result = aggregate_votes({"one": {1: 4}, "two": {}}, old_line_count=1, threshold=1)
        self.assertIsNone(result.records[1].judge_predictions["two"])


class TestEnsemble(unittest.TestCase):
    def test_default_has_eight_judges_and_runs_on_identical_input(self):
        engine = EnsembleDiffEngine()
        self.assertEqual(len(engine.judges), 8)
        self.assertEqual(engine.diff(["alpha"], ["alpha"]), ({1: 1}, [], []))

    def test_ensemble_classifies_unresolved_old_lines(self):
        class AbstainingJudge:
            name = "abstainer"

            def diff(self, old_lines, new_lines):
                return {}, list(range(1, len(old_lines) + 1)), list(range(1, len(new_lines) + 1))

        engine = EnsembleDiffEngine([AbstainingJudge()])
        report = engine.analyze(["old"], ["new"])
        self.assertEqual(report.voting.records[1].status, "insufficient-votes")
        self.assertEqual(engine.diff(["old"], ["new"]), ({}, [1], [1]))


if __name__ == "__main__":
    unittest.main()
