"""Tests for the explicitly selected Together-compatible endpoint backend."""
from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from types import SimpleNamespace
from unittest.mock import patch

from mlguard import audit_service
from mlguard.config import InferenceConfigurationError, resolve_inference_mode
from mlguard.leak_hunter import AdaptionInferenceError
from mlguard.pipeline import MLGuardPipeline
from mlguard.together_backend import TogetherInferenceBackend, TRAINING_COMPATIBLE_INSTRUCTION


class FakeClient:
    def __init__(self, content):
        self.content = content
        self.chat = self
        self.completions = self
        self.kwargs = None

    def create(self, **kwargs):
        self.kwargs = kwargs
        message = SimpleNamespace(content=self.content)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=message)],
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15),
        )


class TogetherBackendTests(unittest.TestCase):
    def test_prompt_and_model_are_sent_to_selected_endpoint(self):
        fake = FakeClient('{"issues":["TARGET_LEAKAGE"],"metric_checks":[]}')
        backend = TogetherInferenceBackend(api_key="test-key", model="endpoint-id", client=fake)
        result = backend.infer("The target is used as a feature.")
        self.assertEqual(result, {"issues": ["TARGET_LEAKAGE"], "metric_checks": []})
        self.assertEqual(fake.kwargs["model"], "endpoint-id")
        self.assertTrue(fake.kwargs["messages"][0]["content"].startswith(TRAINING_COMPATIBLE_INSTRUCTION))
        self.assertEqual(fake.kwargs["temperature"], 0)

    def test_rejects_invalid_labels_and_schema_without_fallback(self):
        fake = FakeClient('{"issues":["NOT_A_LABEL"],"metric_checks":[]}')
        backend = TogetherInferenceBackend(api_key="test-key", model="endpoint-id", client=fake)
        with self.assertRaises(AdaptionInferenceError):
            backend.infer("private experiment")
        self.assertEqual(backend.last_metadata["error_category"], "HOSTED_SCHEMA_ERROR")

    def test_parses_qwen_reasoning_block_and_json_fence(self):
        fake = FakeClient('<think>reasoning</think>\n```json\n{"issues":[],"metric_checks":[]}\n```')
        backend = TogetherInferenceBackend(api_key="test-key", model="endpoint-id", client=fake)
        self.assertEqual(backend.infer("No leakage."), {"issues": [], "metric_checks": []})

    def test_requires_explicit_provider_credentials_and_endpoint(self):
        with patch.dict(os.environ, {"MLGUARD_INFERENCE": "together"}, clear=True):
            with self.assertRaises(InferenceConfigurationError):
                resolve_inference_mode()
        with patch.dict(os.environ, {"MLGUARD_INFERENCE": "together", "TOGETHER_API_KEY": "test"}, clear=True):
            with self.assertRaises(InferenceConfigurationError):
                resolve_inference_mode()
        with patch.dict(os.environ, {
            "MLGUARD_INFERENCE": "together", "TOGETHER_API_KEY": "test",
            "MLGUARD_MODEL": "endpoint-id",
        }, clear=True):
            self.assertEqual(resolve_inference_mode(), "together")

    def test_metric_medic_recomputes_metrics_from_confusion_matrix(self):
        fake = FakeClient('{"issues":[],"metric_checks":[{"field":"accuracy","reported":0.5,"correct":0.1}]}')
        backend = TogetherInferenceBackend(api_key="test-key", model="endpoint-id", client=fake)
        description = "TP=40, FP=10, FN=20, TN=30. Accuracy=0.50."
        pipeline = MLGuardPipeline(backend)
        result = pipeline.analyze(description)
        self.assertEqual(result["metric_checks"][0]["field"], "accuracy")
        self.assertAlmostEqual(result["metric_checks"][0]["correct"], 0.7)

    def test_audit_service_reports_together_mode_and_metadata(self):
        fake = FakeClient('{"issues":["TARGET_LEAKAGE"],"metric_checks":[]}')
        backend = TogetherInferenceBackend(api_key="test-key", model="endpoint-id", client=fake)
        reply = audit_service.analyze_description(
            "The target is included as a feature.",
            pipeline_factory=lambda: (MLGuardPipeline(backend), backend, "together"),
        )
        self.assertEqual(reply.status, 200)
        self.assertEqual(reply.body["mode"], "together")
        self.assertEqual(reply.body["model"], "endpoint-id")
        self.assertIn("token_usage", reply.body["inference"])

    def test_failed_provider_call_is_sanitized_and_not_fallback(self):
        class Unauthorized(Exception):
            status_code = 401
            body = {"message": "bad api_key=secret-test"}

        class BrokenClient:
            def __init__(self):
                self.chat = self
                self.completions = self

            def create(self, **kwargs):
                raise Unauthorized("bad api_key=secret-test")

        backend = TogetherInferenceBackend(api_key="secret-test", model="endpoint-id", client=BrokenClient())
        with self.assertRaises(AdaptionInferenceError) as caught:
            backend.infer("private experiment")
        self.assertEqual(caught.exception.code, "HOSTED_AUTH_ERROR")
        self.assertNotIn("secret-test", str(caught.exception.diagnostics))
        self.assertNotIn("private experiment", str(caught.exception.diagnostics))


if __name__ == "__main__":
    unittest.main()
