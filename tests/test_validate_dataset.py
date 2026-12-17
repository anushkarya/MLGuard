import json
import csv
import tempfile
import unittest
from pathlib import Path

from scripts.validate_dataset import audit_dataset, audit_pilot, validate_completion


class ValidateCompletionTests(unittest.TestCase):
    def test_valid_output(self):
        self.assertEqual(validate_completion('{"issues":["TARGET_LEAKAGE"],"metric_checks":[]}'), [])

    def test_rejects_unknown_label_and_wrong_schema(self):
        findings = validate_completion('{"issues":["MADE_UP"],"metric_checks":[],"extra":1}')
        self.assertIn("completion_keys_invalid", findings)
        self.assertIn("unknown_issue_label:MADE_UP", findings)

    def test_flags_metric_values_out_of_range(self):
        value = json.dumps({"issues": [], "metric_checks": [{"field": "accuracy", "reported": 1.2, "correct": 1.2}]})
        findings = validate_completion(value)
        self.assertIn("metric_check_1_reported_outside_0_1", findings)

    def test_rejects_non_object_json(self):
        self.assertEqual(validate_completion("[]"), ["completion_json_invalid: completion is not a JSON object"])


class FileAuditTests(unittest.TestCase):
    def test_audits_csv_rows_and_pilot_lines(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            dataset = root / "dataset.csv"
            with dataset.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(["prompt", "completion", "expand_row_source", "domain"])
                writer.writerow(["p", '{"issues":[],"metric_checks":[]}', "original", "test"])
            rows, summary = audit_dataset(dataset)
            self.assertEqual(len(rows), 1)
            self.assertEqual(summary["pass_rows"], 1)
            pilot = root / "pilot.jsonl"
            pilot.write_text(json.dumps({"prompt": "x", "completion": '{"issues":[],"metric_checks":[]}', "metadata": {}}) + "\n", encoding="utf-8")
            self.assertEqual(audit_pilot(pilot)["status"], "PASS")


if __name__ == "__main__":
    unittest.main()