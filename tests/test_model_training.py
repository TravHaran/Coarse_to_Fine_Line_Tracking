import tempfile
import unittest
from pathlib import Path

from src.main.features import FEATURE_NAMES, JUDGE_NAMES
from src.main.model_store import (
    ConstantProbabilityModel,
    ModelCompatibilityError,
    UntrustedModelError,
    correct_class_probability,
    load_reliability_bundle,
    save_reliability_bundle,
)
from src.main.reliability_data import ReliabilityExample
from src.main.synthetic_data import SourceLine, SyntheticPair
from src.main.train_reliability import select_validation_weight_threshold, train_reliability_models


def _example(judge, source, label, value):
    features = {name: float(value) for name in FEATURE_NAMES}
    return ReliabilityExample(judge, source, 1, 1, features, label, ("modified",))


class TestReliabilityTraining(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        training = []
        validation = []
        for judge in JUDGE_NAMES:
            for index in range(60):
                training.append(
                    _example(judge, f"train-{index // 10}", index % 2, float(index % 2))
                )
            for index in range(10):
                validation.append(
                    _example(judge, f"validation-{index}", index % 2, float(index % 2))
                )
        cls.bundle, cls.metrics = train_reliability_models(
            training,
            validation,
            hyperparameters={"max_depth": 3, "min_samples_leaf": 2},
            random_seed=91,
        )

    def test_constant_probability_fallback_handles_one_class(self):
        model = ConstantProbabilityModel(1.0, len(FEATURE_NAMES))
        self.assertEqual(correct_class_probability(model, [0.0] * len(FEATURE_NAMES)), 1.0)
        model = ConstantProbabilityModel(0.0, len(FEATURE_NAMES))
        self.assertEqual(correct_class_probability(model, [0.0] * len(FEATURE_NAMES)), 0.0)

    def test_trains_eight_models_and_reports_class_balance_and_validation_metrics(self):
        bundle, metrics = self.bundle, self.metrics
        self.assertEqual(tuple(bundle["judge_names"]), JUDGE_NAMES)
        self.assertEqual(set(bundle["models"]), set(JUDGE_NAMES))
        self.assertEqual(len(bundle["feature_names"]), len(FEATURE_NAMES))
        self.assertTrue(bundle["hyperparameter_tuning"]["enabled"])
        for judge in JUDGE_NAMES:
            self.assertEqual(metrics[judge]["training_examples"], 60)
            self.assertEqual(metrics[judge]["class_distribution"], {"incorrect": 30, "correct": 30})
            self.assertIsNotNone(metrics[judge]["validation_brier_score"])
            self.assertIn("validation_precision", metrics[judge])
            self.assertIn("validation_recall", metrics[judge])
            self.assertEqual(metrics[judge]["tree_depth"], 1)
            self.assertEqual(set(metrics[judge]["feature_importance"]), set(FEATURE_NAMES))
            self.assertEqual(metrics[judge]["selected_hyperparameters"]["kind"], "decision_tree")

    def test_one_class_and_no_example_models_are_supported(self):
        training = [_example(judge, "single", 1, 1.0) for judge in JUDGE_NAMES[:1]]
        bundle, metrics = train_reliability_models(training, [], random_seed=4)
        self.assertEqual(metrics[JUDGE_NAMES[0]]["model_kind"], "constant_probability")
        self.assertEqual(
            metrics[JUDGE_NAMES[0]]["class_distribution"], {"incorrect": 0, "correct": 1}
        )
        self.assertEqual(metrics[JUDGE_NAMES[1]]["training_examples"], 0)
        self.assertEqual(
            correct_class_probability(bundle["models"][JUDGE_NAMES[0]], [0.0] * len(FEATURE_NAMES)),
            1.0,
        )
        self.assertEqual(
            correct_class_probability(bundle["models"][JUDGE_NAMES[1]], [0.0] * len(FEATURE_NAMES)),
            0.0,
        )

    def test_model_bundle_serializes_and_requires_explicit_trust(self):
        bundle = self.bundle
        with tempfile.TemporaryDirectory() as temporary_directory:
            destination = Path(temporary_directory) / "models" / "model.joblib"
            save_reliability_bundle(bundle, destination)
            with self.assertRaises(UntrustedModelError):
                load_reliability_bundle(destination)
            loaded = load_reliability_bundle(destination, trusted=True)
            self.assertEqual(tuple(loaded["feature_names"]), FEATURE_NAMES)
            self.assertEqual(tuple(loaded["judge_names"]), JUDGE_NAMES)
            self.assertGreaterEqual(
                correct_class_probability(
                    loaded["models"][JUDGE_NAMES[0]], [0.0] * len(FEATURE_NAMES)
                ),
                0.0,
            )

    def test_model_schema_rejects_incompatible_feature_order(self):
        invalid = dict(self.bundle)
        invalid["feature_names"] = tuple(reversed(FEATURE_NAMES))
        with self.assertRaises(ModelCompatibilityError):
            save_reliability_bundle(invalid, "unused.joblib")

    def test_model_loader_rejects_incompatible_sklearn_version(self):
        invalid = dict(self.bundle)
        invalid["dependency_versions"] = dict(invalid["dependency_versions"])
        invalid["dependency_versions"]["scikit-learn"] = "99.0.0"
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "incompatible.joblib"
            save_reliability_bundle(invalid, path)
            with self.assertRaisesRegex(ModelCompatibilityError, "scikit-learn"):
                load_reliability_bundle(path, trusted=True)

    def test_missing_model_has_clear_error(self):
        with self.assertRaisesRegex(FileNotFoundError, "Reliability model not found"):
            load_reliability_bundle("does-not-exist.joblib", trusted=True)

    def test_decision_threshold_is_selected_from_validation_pairs(self):
        source_lines = (SourceLine(1, "alpha = 1"), SourceLine(2, "return alpha"))
        validation_pair = SyntheticPair(
            "validation-source",
            source_lines,
            source_lines,
            {1: 1, 2: 2},
            (),
        )
        models = {judge: ConstantProbabilityModel(1.0, len(FEATURE_NAMES)) for judge in JUDGE_NAMES}
        threshold, metrics = select_validation_weight_threshold(models, [validation_pair])
        self.assertEqual(threshold, 2.0)
        self.assertEqual(metrics["validation_correct"], 2)
        self.assertEqual(metrics["validation_accepted"], 2)
        self.assertEqual(metrics["validation_f1"], 1.0)


if __name__ == "__main__":
    unittest.main()
