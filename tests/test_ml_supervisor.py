import contextlib
import io
import tempfile
import unittest
from pathlib import Path

from src.main.features import FEATURE_NAMES, JUDGE_NAMES
from src.main.main import main
from src.main.ml_supervisor import MLReliabilitySupervisor
from src.main.model_store import ConstantProbabilityModel, save_reliability_bundle


class LengthReliabilityModel:
    classes_ = (0, 1)

    def predict_proba(self, rows):
        output = []
        for row in rows:
            probability = 0.1 if row[0] < 1.0 else 0.9
            output.append([1.0 - probability, probability])
        return output


class TestMLReliabilitySupervisor(unittest.TestCase):
    @staticmethod
    def _bundle(models=None):
        return {
            "schema_version": 1,
            "feature_names": FEATURE_NAMES,
            "judge_names": JUDGE_NAMES,
            "models": models
            or {name: ConstantProbabilityModel(1.0, len(FEATURE_NAMES)) for name in JUDGE_NAMES},
            "hyperparameters": {},
            "training_corpus_config": {},
            "random_seed": 42,
            "dependency_versions": {},
            "validation_metrics": {},
            "minimum_candidate_weight": 0.5,
        }

    def test_inference_recalculates_probabilities_for_each_line(self):
        bundle = self._bundle({name: LengthReliabilityModel() for name in JUDGE_NAMES})
        engine = MLReliabilitySupervisor(bundle, use_movement=False)
        report = engine.analyze(["x", "long_identifier = 1;"], ["x", "long_identifier = 1;"])
        self.assertNotEqual(
            report.judge_reliabilities["Myers-Line"][1],
            report.judge_reliabilities["Myers-Line"][2],
        )
        self.assertIn(1, report.features["Myers-Line"])
        self.assertEqual(report.voting.mapping, {1: 1, 2: 2})

    def test_incompatible_feature_order_is_rejected(self):
        bundle = self._bundle()
        bundle["feature_names"] = tuple(reversed(FEATURE_NAMES))
        with self.assertRaisesRegex(ValueError, "feature names/order"):
            MLReliabilitySupervisor(bundle)

    def test_ml_cli_loads_model_explicitly_and_verbose_mode_displays_features(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            old = root / "old.py"
            new = root / "new.py"
            old.write_text("x\nlong_identifier = 1;\n", encoding="utf-8")
            new.write_text("x\nlong_identifier = 1;\n", encoding="utf-8")
            model_path = root / "reliability.joblib"
            save_reliability_bundle(self._bundle(), model_path)
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                status = main(
                    [
                        str(old),
                        str(new),
                        "--strategy",
                        "ml",
                        "--model",
                        str(model_path),
                        "--verbose",
                    ]
                )
            self.assertEqual(status, 0)
            rendered = output.getvalue()
            self.assertIn("reliability=1.000", rendered)
            self.assertIn("features:", rendered)
            self.assertIn("Weighted vote distribution:", rendered)
            self.assertIn("Old file line    New file line", rendered)

    def test_ml_cli_requires_an_explicit_model(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            old = root / "old.py"
            new = root / "new.py"
            old.write_text("x\n", encoding="utf-8")
            new.write_text("x\n", encoding="utf-8")
            errors = io.StringIO()
            with contextlib.redirect_stderr(errors):
                status = main([str(old), str(new), "--strategy", "ml"])
            self.assertEqual(status, 2)
            self.assertIn("requires --model", errors.getvalue())

    def test_ml_cli_reports_missing_model_without_retraining(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            old = root / "old.py"
            new = root / "new.py"
            old.write_text("x\n", encoding="utf-8")
            new.write_text("x\n", encoding="utf-8")
            errors = io.StringIO()
            with contextlib.redirect_stderr(errors):
                status = main(
                    [
                        str(old),
                        str(new),
                        "--strategy",
                        "ml",
                        "--model",
                        str(root / "missing.joblib"),
                    ]
                )
            self.assertEqual(status, 2)
            self.assertIn("Reliability model not found", errors.getvalue())


if __name__ == "__main__":
    unittest.main()
