import unittest

from src.main.adaptive_voting import adaptive_weighted_vote


class TestAdaptiveWeightedVoting(unittest.TestCase):
    def test_candidate_weighting_and_per_line_reliability(self):
        names = [
            "Myers-Line",
            "Minimal-Line",
            "Patience-Line",
            "Histogram-Line",
            "Myers-Token",
            "Minimal-Token",
            "Patience-Token",
            "Histogram-Token",
        ]
        predictions = {
            name: (
                {1: (12 if index in (2, 3) else 8), 2: 3}
                if index < 4
                else {1: (12 if index == 7 else 8), 2: 3}
            )
            for index, name in enumerate(names)
        }
        reliabilities = {
            "Myers-Line": {1: 0.20, 2: 0.10},
            "Minimal-Line": {1: 0.20, 2: 0.10},
            "Patience-Line": {1: 0.85, 2: 0.80},
            "Histogram-Line": {1: 0.95, 2: 0.80},
            "Myers-Token": {1: 0.15, 2: 0.20},
            "Minimal-Token": {1: 0.15, 2: 0.20},
            "Patience-Token": {1: 0.20, 2: 0.90},
            "Histogram-Token": {1: 0.90, 2: 0.90},
        }
        result = adaptive_weighted_vote(predictions, reliabilities, 2)
        self.assertEqual(result.mapping, {1: 12, 2: 3})
        self.assertAlmostEqual(result.decisions[1].candidate_shares[12], 0.75)
        self.assertAlmostEqual(
            result.decisions[1].normalized_judge_weights["Histogram-Token"], 0.25
        )
        self.assertNotEqual(
            result.decisions[1].normalized_judge_weights["Myers-Line"],
            result.decisions[2].normalized_judge_weights["Myers-Line"],
        )

    def test_strictly_more_than_half_and_absolute_weight_are_required(self):
        predictions = {"a": {1: 2}, "b": {1: 3}}
        reliabilities = {"a": {1: 0.5}, "b": {1: 0.5}}
        result = adaptive_weighted_vote(predictions, reliabilities, 1, minimum_candidate_weight=0.1)
        self.assertEqual(result.mapping, {})
        self.assertEqual(result.decisions[1].status, "tied-candidates")

        predictions = {"a": {1: 2}, "b": {1: 2}, "c": {1: 3}, "d": {1: 4}}
        reliabilities = {"a": {1: 0.2}, "b": {1: 0.2}, "c": {1: 0.35}, "d": {1: 0.25}}
        result = adaptive_weighted_vote(predictions, reliabilities, 1, minimum_candidate_weight=0.1)
        self.assertEqual(result.mapping, {})
        self.assertEqual(result.decisions[1].status, "insufficient-weight-share")

        predictions = {"a": {1: 2}}
        reliabilities = {"a": {1: 0.2}}
        result = adaptive_weighted_vote(predictions, reliabilities, 1, minimum_candidate_weight=0.5)
        self.assertEqual(result.decisions[1].candidate_shares[2], 1.0)
        self.assertEqual(result.decisions[1].status, "insufficient-absolute-weight")

    def test_zero_reliability_and_abstentions_do_not_force_deletions(self):
        predictions = {"active": {1: 2}, "abstaining": {}}
        reliabilities = {"active": {1: 0.0}, "abstaining": {}}
        result = adaptive_weighted_vote(predictions, reliabilities, 1)
        self.assertEqual(result.mapping, {})
        self.assertEqual(result.decisions[1].status, "zero-reliability")
        self.assertIsNone(result.decisions[1].judge_predictions["abstaining"])
        self.assertEqual(result.decisions[1].normalized_judge_weights["active"], 0.0)

    def test_no_candidate_is_unresolved(self):
        result = adaptive_weighted_vote({"judge": {}}, {"judge": {}}, 2)
        self.assertEqual(result.mapping, {})
        self.assertEqual(result.decisions[1].status, "zero-reliability")
        self.assertEqual(result.decisions[2].status, "zero-reliability")

    def test_mapping_conflict_prefers_stronger_share_and_records_loser(self):
        predictions = {
            "a": {1: 5, 2: 5},
            "b": {1: 5, 2: 6},
            "c": {1: 6, 2: 5},
        }
        reliabilities = {
            "a": {1: 0.9, 2: 0.9},
            "b": {1: 0.2, 2: 0.2},
            "c": {1: 0.1, 2: 0.0},
        }
        result = adaptive_weighted_vote(predictions, reliabilities, 2, minimum_candidate_weight=0.1)
        self.assertEqual(result.mapping, {1: 5})
        self.assertEqual(len(result.conflicts), 1)
        self.assertEqual(result.conflicts[0].new_line, 5)
        self.assertEqual(result.conflicts[0].winning_old_line, 1)
        self.assertEqual(result.decisions[2].status, "unresolved-conflict-lost")

    def test_conflict_with_identical_evidence_remains_unresolved(self):
        predictions = {"a": {1: 5, 2: 5}, "b": {1: 5, 2: 5}}
        reliabilities = {"a": {1: 0.8, 2: 0.8}, "b": {1: 0.8, 2: 0.8}}
        result = adaptive_weighted_vote(predictions, reliabilities, 2)
        self.assertEqual(result.mapping, {})
        self.assertEqual(result.conflicts[0].status, "tied-evidence")
        self.assertIsNone(result.conflicts[0].winning_old_line)
        self.assertEqual(result.decisions[1].status, "unresolved-conflict-tie")
        self.assertEqual(result.decisions[2].status, "unresolved-conflict-tie")

    def test_incomplete_or_invalid_reliability_inputs_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "same judge names"):
            adaptive_weighted_vote({"a": {}}, {"b": {}}, 0)
        with self.assertRaisesRegex(ValueError, "Missing reliability"):
            adaptive_weighted_vote({"a": {1: 1}}, {"a": {}}, 1)
        with self.assertRaisesRegex(ValueError, "must be in \\[0, 1\\]"):
            adaptive_weighted_vote({"a": {1: 1}}, {"a": {1: 1.5}}, 1)

    def test_final_mapping_is_one_to_one_and_uses_one_based_lines(self):
        predictions = {"a": {1: 2, 2: 3}, "b": {1: 2, 2: 3}}
        reliabilities = {"a": {1: 0.8, 2: 0.9}, "b": {1: 0.8, 2: 0.9}}
        result = adaptive_weighted_vote(predictions, reliabilities, 2)
        self.assertEqual(result.mapping, {1: 2, 2: 3})
        self.assertEqual(len(result.mapping), len(set(result.mapping.values())))


if __name__ == "__main__":
    unittest.main()
