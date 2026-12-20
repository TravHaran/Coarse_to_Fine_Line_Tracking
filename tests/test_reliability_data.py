import unittest

from src.main.features import FEATURE_NAMES
from src.main.reliability_data import (
    build_labeled_examples,
    default_judges,
    examples_by_judge,
    validate_split_isolation,
)
from src.main.synthetic_data import MutationEvent, SourceLine, SyntheticPair


class FakeJudge:
    def __init__(self, name, mapping):
        self.name = name
        self.mapping = mapping

    def diff(self, old_lines, new_lines):
        matched_old = set(self.mapping)
        matched_new = set(self.mapping.values())
        return (
            self.mapping,
            [line for line in range(1, len(old_lines) + 1) if line not in matched_old],
            [line for line in range(1, len(new_lines) + 1) if line not in matched_new],
        )


class TestReliabilityTrainingRows(unittest.TestCase):
    def setUp(self):
        old = (SourceLine(1, "alpha = 1"), SourceLine(2, "return alpha"))
        new = (SourceLine(1, "alpha = 1"), SourceLine(2, "return alpha"))
        self.pair = SyntheticPair(
            "source-A",
            old,
            new,
            {1: 1, 2: 2},
            (MutationEvent("rename_identifier", (1,)),),
        )

    def test_correct_incorrect_labels_and_abstention_are_distinct(self):
        judges = [
            FakeJudge("correct", {1: 1, 2: 2}),
            FakeJudge("incorrect", {1: 2, 2: 1}),
            FakeJudge("abstaining", {1: 1}),
        ]
        examples = build_labeled_examples([self.pair], judges, use_movement=False)
        by_judge = examples_by_judge(examples)
        self.assertEqual([example.label for example in by_judge["correct"]], [1, 1])
        self.assertEqual([example.label for example in by_judge["incorrect"]], [0, 0])
        self.assertEqual([example.old_line for example in by_judge["abstaining"]], [1])
        self.assertEqual([example.label for example in by_judge["abstaining"]], [1])
        self.assertEqual(sum(example.judge_name == "abstaining" for example in examples), 1)

    def test_training_rows_have_ground_truth_free_features_and_change_metadata(self):
        examples = build_labeled_examples(
            [self.pair],
            [FakeJudge("one", {1: 1})],
            use_movement=False,
        )
        example = examples[0]
        self.assertEqual(tuple(example.features), FEATURE_NAMES)
        self.assertEqual(example.label, 1)
        self.assertEqual(example.mutation_categories, ("rename_identifier",))
        self.assertEqual(example.source_id, "source-A")

    def test_standard_judge_order_is_the_existing_eight_judges(self):
        self.assertEqual(
            [judge.name for judge in default_judges()],
            [
                "Myers-Line",
                "Minimal-Line",
                "Patience-Line",
                "Histogram-Line",
                "Myers-Token",
                "Minimal-Token",
                "Patience-Token",
                "Histogram-Token",
            ],
        )

    def test_split_validator_rejects_source_file_leakage(self):
        with self.assertRaisesRegex(ValueError, "appears in both"):
            validate_split_isolation({"train": [self.pair], "test": [self.pair]})

    def test_split_validator_allows_unique_file_groups(self):
        other_pair = SyntheticPair(
            "source-B",
            self.pair.old_lines,
            self.pair.new_lines,
            self.pair.ground_truth,
            self.pair.events,
        )
        validate_split_isolation({"train": [self.pair], "test": [other_pair]})


if __name__ == "__main__":
    unittest.main()
