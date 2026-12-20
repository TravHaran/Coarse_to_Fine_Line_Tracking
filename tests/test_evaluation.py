import tempfile
import unittest
from pathlib import Path

from src.main.baseline_diff import BaselineDiffEngine
from src.main.dataset_loader import DatasetPair
from src.main.evaluation import EvaluationMode, aggregate_results, evaluate_pair


class TestEvaluation(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        root = Path(self.temporary_directory.name)
        self.old_file = root / "old.txt"
        self.new_file = root / "new.txt"
        self.old_file.write_text("same\ndeleted\n", encoding="utf-8")
        self.new_file.write_text("same\ninserted\n", encoding="utf-8")
        self.pair = DatasetPair(
            "fixture",
            root / "mapping.xml",
            self.old_file,
            self.new_file,
            ((1, 1), (2, -1)),
        )
        self.engine = BaselineDiffEngine()

    def tearDown(self):
        self.temporary_directory.cleanup()

    def test_partial_evaluation_does_not_call_unmatched_a_deletions(self):
        result = evaluate_pair(self.engine, self.pair, EvaluationMode.PARTIAL)
        self.assertEqual(result.total_ground_truth_mappings, 2)
        self.assertEqual(result.correct_mappings, 1)
        self.assertEqual(result.incorrect_mappings, 0)
        self.assertEqual(result.missing_predictions, 0)
        self.assertEqual(result.mapping_accuracy, 1.0)
        self.assertEqual(result.unmatched_old_lines, 1)
        self.assertEqual(result.unmatched_new_lines, 1)

    def test_evaluator_normalizes_source_files_before_diffing(self):
        self.old_file.write_text("  INT    x = 1; \n", encoding="utf-8")
        self.new_file.write_text("int x = 1;\n", encoding="utf-8")
        pair = DatasetPair(
            "normalized-fixture",
            self.pair.mapping_file,
            self.old_file,
            self.new_file,
            ((1, 1),),
        )
        result = evaluate_pair(self.engine, pair, EvaluationMode.PARTIAL)
        self.assertEqual(result.correct_mappings, 1)
        self.assertEqual(result.mapping_accuracy, 1.0)

    def test_standalone_evaluation_interprets_unmatched_old_as_minus_one(self):
        result = evaluate_pair(self.engine, self.pair, EvaluationMode.STANDALONE)
        self.assertEqual(result.correct_mappings, 2)
        self.assertEqual(result.incorrect_mappings, 1)  # unannotated inserted line
        self.assertEqual(result.missing_predictions, 0)
        self.assertAlmostEqual(result.precision, 2 / 3)
        self.assertEqual(result.mapping_accuracy, 1.0)

    def test_missing_and_incorrect_predictions_are_distinguished(self):
        class EmptyPredictionEngine:
            def diff(self, old_lines, new_lines):
                return {}, [1, 2], [1, 2]

        result = evaluate_pair(EmptyPredictionEngine(), self.pair, EvaluationMode.PARTIAL)
        self.assertEqual(result.correct_mappings, 0)
        self.assertEqual(result.incorrect_mappings, 0)
        self.assertEqual(result.missing_predictions, 1)
        self.assertEqual(result.mapping_accuracy, 0.0)

    def test_detailed_error_uses_original_content(self):
        result = evaluate_pair(self.engine, self.pair, EvaluationMode.STANDALONE, detailed=True)
        self.assertEqual(len(result.errors), 1)
        error = result.errors[0]
        self.assertEqual(error.old_line, -1)
        self.assertEqual(error.old_content, "")
        self.assertEqual(error.expected_new_line, -1)
        self.assertEqual(error.predicted_new_line, 2)
        self.assertEqual(error.predicted_new_content, "inserted")

    def test_aggregate_results_calculates_rates_from_counts(self):
        rows = [
            evaluate_pair(self.engine, self.pair, EvaluationMode.PARTIAL),
            evaluate_pair(self.engine, self.pair, EvaluationMode.PARTIAL),
        ]
        total = aggregate_results(rows)
        self.assertEqual(total.total_ground_truth_mappings, 4)
        self.assertEqual(total.correct_mappings, 2)
        self.assertEqual(
            total.execution_time_seconds, sum(row.execution_time_seconds for row in rows)
        )
        self.assertEqual(total.mapping_accuracy, 1.0)


if __name__ == "__main__":
    unittest.main()
