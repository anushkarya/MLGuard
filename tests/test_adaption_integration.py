import json
import os
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mlguard.config import InferenceConfigurationError, resolve_inference_mode
from mlguard.leak_hunter import AdaptionInferenceBackend, AdaptionInferenceError
from mlguard.pipeline import InvalidModelOutputError, MLGuardPipeline


class AdaptionAdapterTests(unittest.TestCase):
    def setUp(self):
        self.experiment = "No supported methodological concern."
        self.good_json = '{"issues":["TARGET_LEAKAGE"],"metric_checks":[]}'

    def test_configured_credentials_select_adaption_by_default(self):
        with patch.dict(os.environ, {"ADAPTION_API_KEY": "test-key", "ADAPTION_MODEL": "qwen3.5-397b"}, clear=False):
            os.environ.pop("MLGUARD_INFERENCE", None)
            self.assertEqual(resolve_inference_mode(), "adaption")

    def test_rule_based_must_be_explicit(self):
        with patch.dict(os.environ, {"MLGUARD_INFERENCE": "rule_based", "ADAPTION_API_KEY": "test-key", "ADAPTION_MODEL": "qwen3.5-397b"}):
            self.assertEqual(resolve_inference_mode(), "rule_based")

    def test_missing_credentials_does_not_select_fallback(self):
        with patch.dict(os.environ, {"MLGUARD_INFERENCE": "auto", "ADAPTION_API_KEY": "", "ADAPTION_MODEL": ""}):
            with self.assertRaises(InferenceConfigurationError):
                resolve_inference_mode()

    def backend_with_mock(self, text, status="completed", usage=None, incomplete_reason=None):
        response = types.SimpleNamespace(output_text=text, status=status, usage=usage,
                                         incomplete_details=(types.SimpleNamespace(reason=incomplete_reason)
                                                             if incomplete_reason else None))
        calls = []
        client_options = []
        class Responses:
            def create(inner, **kwargs):
                calls.append(kwargs)
                return types.SimpleNamespace(status_code=200, parse=lambda: response)
        fake_client = types.SimpleNamespace(responses=types.SimpleNamespace(with_raw_response=Responses()))
        fake_module = types.ModuleType("adaption")
        def construct(**kwargs):
            client_options.append(kwargs)
            return fake_client
        fake_module.Adaption = construct
        return AdaptionInferenceBackend("test-key", "qwen3.5-397b"), fake_module, calls, client_options

    def backend_with_error(self, exception):
        client_options = []
        class Responses:
            def create(inner, **kwargs):
                raise exception
        fake_client = types.SimpleNamespace(responses=types.SimpleNamespace(with_raw_response=Responses()))
        fake_module = types.ModuleType("adaption")
        def construct(**kwargs):
            client_options.append(kwargs)
            return fake_client
        fake_module.Adaption = construct
        return AdaptionInferenceBackend("test-secret-key", "qwen3.5-397b"), fake_module, client_options

    def test_sdk_call_uses_configured_model_and_parses_canonical_response(self):
        backend, fake, calls, client_options = self.backend_with_mock(self.good_json, usage=types.SimpleNamespace(input_tokens=12, output_tokens=7, total_tokens=19))
        with patch.dict(sys.modules, {"adaption": fake}):
            result = backend.infer(self.experiment)
        self.assertEqual(result["issues"], ["TARGET_LEAKAGE"])
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["model"], "qwen3.5-397b")
        self.assertEqual(calls[0]["max_output_tokens"], 1200)
        self.assertIn("ONLY valid JSON", calls[0]["instructions"])
        self.assertIn('"issues":[],"metric_checks":[]', calls[0]["instructions"])
        self.assertEqual(calls[0]["input"], self.experiment)
        self.assertEqual(client_options[0]["max_retries"], 0)
        self.assertEqual(backend.last_metadata["upstream_http_status"], 200)
        self.assertTrue(backend.last_metadata["response_object_received"])
        self.assertTrue(backend.last_metadata["output_extraction_succeeded"])
        self.assertTrue(backend.last_metadata["json_parsing_succeeded"])
        self.assertEqual(backend.last_metadata["token_usage"]["total_tokens"], 19)

    def test_empty_findings_are_valid(self):
        backend, fake, _, _ = self.backend_with_mock('{"issues":[],"metric_checks":[]}')
        with patch.dict(sys.modules, {"adaption": fake}):
            result = MLGuardPipeline(backend).analyze(self.experiment)
        self.assertEqual(result["issues"], [])
        self.assertEqual(result["metric_checks"], [])
        self.assertTrue(backend.last_metadata["schema_validation_succeeded"])

    def test_incomplete_output_is_discarded_before_parsing_or_schema_validation(self):
        usage = types.SimpleNamespace(input_tokens=151, output_tokens=1200, total_tokens=1351)
        backend, fake, calls, _ = self.backend_with_mock(
            '{"issues":["TARGET_LEAKAGE"],"metric_checks":[]}',
            status="incomplete", usage=usage, incomplete_reason="max_output_tokens")
        with patch.dict(sys.modules, {"adaption": fake}):
            with self.assertRaises(AdaptionInferenceError) as caught:
                MLGuardPipeline(backend).analyze(self.experiment)
        self.assertEqual(len(calls), 1)
        self.assertEqual(caught.exception.code, "ADAPTION_INCOMPLETE_RESPONSE")
        self.assertEqual(backend.last_metadata["response_status"], "incomplete")
        self.assertEqual(backend.last_metadata["incomplete_reason"], "max_output_tokens")
        self.assertEqual(backend.last_metadata["token_usage"]["output_tokens"], 1200)
        self.assertFalse(backend.last_metadata["output_extraction_succeeded"])
        self.assertFalse(backend.last_metadata["json_parsing_succeeded"])
        self.assertIsNone(backend.last_metadata["schema_validation_succeeded"])

    def test_malformed_response_is_rejected(self):
        backend, fake, _, _ = self.backend_with_mock("not json")
        with patch.dict(sys.modules, {"adaption": fake}):
            with self.assertRaises(AdaptionInferenceError) as caught:
                backend.infer(self.experiment)
        self.assertEqual(caught.exception.code, "ADAPTION_PARSE_ERROR")
        self.assertFalse(backend.last_metadata["json_parsing_succeeded"])

    def test_empty_response_is_diagnostic(self):
        backend, fake, _, _ = self.backend_with_mock(" ")
        with patch.dict(sys.modules, {"adaption": fake}):
            with self.assertRaises(AdaptionInferenceError) as caught:
                backend.infer(self.experiment)
        self.assertEqual(caught.exception.code, "ADAPTION_RESPONSE_ERROR")
        self.assertTrue(backend.last_metadata["output_extraction_succeeded"])

    def test_invalid_issue_label_is_rejected_without_fallback(self):
        backend, fake, _, _ = self.backend_with_mock('{"issues":["MADE_UP"],"metric_checks":[]}')
        # The pipeline validates the model's labels and never swaps in local rules.
        with patch.dict(sys.modules, {"adaption": fake}):
            with self.assertRaises(AdaptionInferenceError) as caught:
                MLGuardPipeline(backend).analyze(self.experiment)
        self.assertEqual(caught.exception.code, "ADAPTION_SCHEMA_ERROR")
        self.assertEqual(backend.last_metadata["error_category"], "ADAPTION_SCHEMA_ERROR")
        self.assertFalse(backend.last_metadata["schema_validation_succeeded"])

    def test_schema_failure_has_distinct_diagnostic(self):
        backend, fake, _, _ = self.backend_with_mock('{"issues":[],"metric_checks":[],"extra":true}')
        with patch.dict(sys.modules, {"adaption": fake}):
            with self.assertRaises(AdaptionInferenceError) as caught:
                MLGuardPipeline(backend).analyze(self.experiment)
        self.assertEqual(caught.exception.code, "ADAPTION_SCHEMA_ERROR")

    def test_model_metric_numbers_are_not_trusted(self):
        text = ('{"issues":[],"metric_checks":[{"field":"accuracy","reported":0.2,"correct":0.9}]}')
        backend, fake, _, _ = self.backend_with_mock(text)
        with patch.dict(sys.modules, {"adaption": fake}):
            result = MLGuardPipeline(backend).analyze("TP=40, FP=10, FN=20, TN=30. Accuracy=0.50.")
        self.assertEqual(result["metric_checks"][0]["correct"], 0.7)
        self.assertEqual(result["metric_checks"][0]["reported"], 0.5)
        self.assertTrue(backend.last_metadata["schema_validation_succeeded"])

    def test_provider_http_status_categories(self):
        cases = [(403, "ADAPTION_PERMISSION_ERROR"), (400, "ADAPTION_REQUEST_ERROR"),
                 (429, "ADAPTION_REQUEST_ERROR"), (500, "ADAPTION_REQUEST_ERROR")]
        for status, expected in cases:
            with self.subTest(status=status):
                exc = RuntimeError("unsafe test-secret-key " + self.experiment)
                exc.status_code = status
                exc.message = f"provider failure {status} test-secret-key"
                exc.body = {"message": f"provider failure {status} test-secret-key"}
                backend, fake, _ = self.backend_with_error(exc)
                with patch.dict(sys.modules, {"adaption": fake}):
                    with self.assertRaises(AdaptionInferenceError) as caught:
                        backend.infer(self.experiment)
                self.assertEqual(caught.exception.code, expected)
                self.assertEqual(backend.last_metadata["upstream_http_status"], status)
                self.assertTrue(backend.last_metadata["response_object_received"])
                self.assertNotIn("test-secret-key", json.dumps(backend.last_metadata))
                self.assertNotIn(self.experiment, json.dumps(backend.last_metadata))

    def test_network_timeout_is_request_error(self):
        exc = TimeoutError("request timed out")
        backend, fake, _ = self.backend_with_error(exc)
        with patch.dict(sys.modules, {"adaption": fake}):
            with self.assertRaises(AdaptionInferenceError) as caught:
                backend.infer(self.experiment)
        self.assertEqual(caught.exception.code, "ADAPTION_REQUEST_ERROR")
        self.assertIsNone(backend.last_metadata["upstream_http_status"])
        self.assertFalse(backend.last_metadata["response_object_received"])


if __name__ == "__main__":
    unittest.main()