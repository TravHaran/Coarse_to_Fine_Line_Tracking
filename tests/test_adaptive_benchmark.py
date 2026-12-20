import json
import tempfile
import unittest
from pathlib import Path

from src.main.adaptive_benchmark import (
    METHOD_ORDER,
    BenchmarkCase,
    _evaluate_case,
    cases_from_dataset,
    load_heldout_synthetic_cases,
)
from src.main.features import FEATURE_NAMES, JUDGE_NAMES
from src.main.model_store import ConstantProbabilityModel


class TestAdaptiveBenchmark(unittest.TestCase):
    def setUp(self):
        self.bundle = {
            "judge_names": JUDGE_NAMES,
            "feature_names": FEATURE_NAMES,
            "models": {
                name: ConstantProbabilityModel(1.0, len(FEATURE_NAMES)) for name in JUDGE_NAMES
            },
            "minimum_candidate_weight": 0.5,
            "validation_metrics": {
                name: {"class_distribution": {"correct": 9, "incorrect": 1}} for name in JUDGE_NAMES
            },
        }

    def test_benchmark_compares_every_required_strategy(self):
        self.assertIn("Python difflib baseline", METHOD_ORDER)
        self.assertIn("Myers-Line", METHOD_ORDER)
        self.assertIn("Histogram-Token", METHOD_ORDER)
        self.assertIn("Strict majority (8)", METHOD_ORDER)
        self.assertIn("Equal active-voter weight", METHOD_ORDER)
        self.assertIn("Static training-accuracy weight", METHOD_ORDER)
        self.assertIn("ML per-line adaptive weight", METHOD_ORDER)
        self.assertIn("Candidate oracle upper bound", METHOD_ORDER)
        self.assertEqual(len(METHOD_ORDER), 14)

    def test_same_predictions_feed_voting_comparisons_and_metrics(self):
        case = BenchmarkCase(
            "fixture",
            "synthetic test",
            ("x = 1;", "return x;", "removed_value;"),
            ("x = 1;", "return x;"),
            {1: 1, 2: 2, 3: -1},
            {1: ("unchanged",), 2: ("modified",), 3: ("deleted",)},
        )
        measurements = _evaluate_case(case, self.bundle, use_movement=True)
        self.assertEqual(set(measurements), set(METHOD_ORDER))
        for method in (
            "Strict majority (8)",
            "Equal active-voter weight",
            "ML per-line adaptive weight",
            "Candidate oracle upper bound",
        ):
            measurement = measurements[method]
            self.assertEqual(measurement.correct, 2)
            self.assertEqual(measurement.incorrect, 0)
            self.assertEqual(measurement.candidate_hits, 2)
            self.assertEqual(measurement.unresolved_old, 1)
            self.assertEqual(measurement.deletions, 1)
            self.assertEqual(measurement.unresolved_deleted, 1)
            self.assertNotIn("deleted", measurement.category_counts)
        self.assertGreater(
            measurements["ML per-line adaptive weight"].ml_inference_overhead_seconds, 0
        )

    def test_group_dataset_keeps_annotations_as_evaluation_only_labels(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            (root / "old.txt").write_text("old\n", encoding="utf-8")
            (root / "new.txt").write_text("new\n", encoding="utf-8")
            (root / "map.xml").write_text(
                '<lineMapping oldFile="old.txt" newFile="new.txt">'
                '<mapping oldLine="1" newLine="1" /></lineMapping>',
                encoding="utf-8",
            )
            from src.main.dataset_loader import load_dataset

            case = cases_from_dataset(load_dataset(root), "group")[0]
            self.assertEqual(case.ground_truth, {1: 1})
            self.assertEqual(case.old_lines, ("old",))
            self.assertFalse(case.categories_by_old_line)

    def test_heldout_synthetic_loader_checks_file_group_isolation(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            train = root / "train.py"
            validation = root / "validation.py"
            test = root / "test.py"
            for source in (train, validation, test):
                source.write_text("x = 1\ny = x + 1\n", encoding="utf-8")
            config = {
                "seed": 13,
                "examples_per_file": 1,
                "max_lines": 10,
                "mutation_config": {
                    "mutation_rate": 1.0,
                    "min_mutations": 1,
                    "max_mutations": 1,
                    "mutation_rates": {"modify_expression": 1.0},
                },
                "splits": {
                    "train": [str(train)],
                    "validation": [str(validation)],
                    "test": [str(test)],
                },
            }
            path = root / "manifest.json"
            path.write_text(json.dumps(config), encoding="utf-8")
            cases = load_heldout_synthetic_cases(path)
            self.assertEqual(len(cases), 1)
            self.assertEqual(cases[0].split, "Held-out synthetic test")
            self.assertTrue(cases[0].name.endswith("test.py"))

            config["splits"]["test"] = [str(train)]
            path.write_text(json.dumps(config), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "overlap"):
                load_heldout_synthetic_cases(path)


if __name__ == "__main__":
    unittest.main()
