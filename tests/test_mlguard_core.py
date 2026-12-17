import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mlguard.leak_hunter import ModelInferenceBackend
from mlguard.metric_medic import ConfusionMatrix, MetricMedic
from mlguard.pipeline import InvalidModelOutputError, MLGuardPipeline
from mlguard.schema import SchemaError, validate_json, validate_result


class MetricMedicTests(unittest.TestCase):
    def setUp(self):
        self.metrics = MetricMedic()
        self.matrix = ConfusionMatrix(tp=40, fp=10, fn=20, tn=30)

    def test_accuracy(self):
        self.assertAlmostEqual(self.metrics.calculate(self.matrix)["accuracy"], 70 / 100)

    def test_precision(self):
        self.assertAlmostEqual(self.metrics.calculate(self.matrix)["precision"], 40 / 50)

    def test_recall(self):
        self.assertAlmostEqual(self.metrics.calculate(self.matrix)["recall"], 40 / 60)

    def test_f1(self):
        values = self.metrics.calculate(self.matrix)
        self.assertAlmostEqual(values["f1"], 2 * values["precision"] * values["recall"] / (values["precision"] + values["recall"]))

    def test_zero_denominators_and_missing_reported_values(self):
        zero = ConfusionMatrix(0, 0, 0, 0)
        self.assertEqual(self.metrics.calculate(zero), {"accuracy": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0})
        self.assertEqual(self.metrics.compare(self.matrix, {"precision": 0.8}), [])

    def test_reported_metrics_tolerance_and_only_incorrect_values(self):
        checks = self.metrics.compare(self.matrix, {"accuracy": 0.7001, "precision": 0.5, "recall": 0.6667})
        self.assertEqual([check["field"] for check in checks], ["precision"])
        self.assertEqual(checks[0]["reported"], 0.5)
        self.assertAlmostEqual(checks[0]["correct"], 0.8)


class PipelineTests(unittest.TestCase):
    def test_one_issue(self):
        result = MLGuardPipeline().analyze("The target outcome was included as a feature in the model.")
        self.assertEqual(result["issues"], ["TARGET_LEAKAGE"])

    def test_multiple_issues_and_metric_errors(self):
        text = ("The target was included as input and the scaler was fitted on the full dataset before splitting. "
                "TP=40, FP=10, FN=20, TN=30. Accuracy=0.50, Precision=0.80, Recall=0.67, F1=0.73.")
        result = MLGuardPipeline().analyze(text)
        self.assertEqual(set(result["issues"]), {"TARGET_LEAKAGE", "PREPROCESSING_LEAKAGE"})
        self.assertEqual([x["field"] for x in result["metric_checks"]], ["accuracy"])

    def test_no_issue_experiment(self):
        result = MLGuardPipeline().analyze("The scaler was fitted on training features and then applied unchanged to test features.")
        self.assertEqual(result, {"issues": [], "metric_checks": []})

    def test_invalid_model_output(self):
        backend = ModelInferenceBackend(lambda _: {"issues": ["NOT_A_LABEL"], "metric_checks": []})
        with self.assertRaises(InvalidModelOutputError):
            MLGuardPipeline(inference=backend).analyze("An experiment description.")

    def test_final_json_schema_compliance(self):
        result = MLGuardPipeline().analyze("Exact duplicate records appear in training and test partitions.")
        encoded = json.dumps(result)
        self.assertEqual(validate_json(encoded), result)
        with self.assertRaises(SchemaError):
            validate_result({"issues": [], "metric_checks": [], "extra": True})


if __name__ == "__main__":
    unittest.main()