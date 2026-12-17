"""Mocked coverage for Gradio Server Mode deployment behavior."""
from __future__ import annotations

import json
import os
import sys
import ast
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import gradio as gr
from fastapi.testclient import TestClient

from mlguard import audit_service, gradio_server
from mlguard.leak_hunter import AdaptionInferenceError
from mlguard.pipeline import MLGuardPipeline
from mlguard.schema import validate_result
from mlguard.security import SlidingWindowRateLimiter


class FakeRequest:
    class Client:
        host = "198.51.100.23"

    client = Client()


class FakeBackend:
    model = "qwen3.5-397b"
    last_metadata = {"response_status": "completed", "schema_validation_succeeded": True}

    def infer(self, _description):
        return {"issues": ["TARGET_LEAKAGE"], "metric_checks": []}


class GradioServerTests(unittest.TestCase):
    TOKEN = "reviewer-test-token-0123456789abcdef"

    def setUp(self):
        self.limiter_patch = patch.object(audit_service, "AUDIT_LIMITER", SlidingWindowRateLimiter())
        self.limiter_patch.start()

    def tearDown(self):
        self.limiter_patch.stop()

    def test_gradio_server_startup_and_frontend_assets(self):
        self.assertIsInstance(gradio_server.app, gr.Server)
        with TestClient(gradio_server.app) as client:
            page = client.get("/")
            js = client.get("/app.js")
            css = client.get("/styles.css")
            health = client.get("/health")
        self.assertEqual(page.status_code, 200)
        self.assertIn("TRUST NOTHING", page.text)
        self.assertEqual(js.status_code, 200)
        self.assertIn("@gradio/client@2.7.2", js.text)
        self.assertEqual(css.status_code, 200)
        self.assertIn("--lime", css.text)
        self.assertEqual(health.json(), {"status": "ok"})

    def test_hosted_entrypoint_uses_python_server_without_ssr_proxy(self):
        entrypoint = Path(__file__).resolve().parents[1] / "huggingface-space" / "app.py"
        namespace = {"__name__": "mlguard_test_entrypoint", "__file__": str(entrypoint)}
        exec(compile(entrypoint.read_text(encoding="utf-8"), str(entrypoint), "exec"), namespace)
        self.assertIs(namespace["demo"], gradio_server.app)
        self.assertEqual(os.environ.get("GRADIO_SSR_MODE"), "false")

        with patch.object(gradio_server, "live_status", return_value={"available": False}), \
                patch.object(gradio_server.app, "launch") as launch:
            gradio_server.main()
        self.assertIs(launch.call_args.kwargs["ssr_mode"], False)
        self.assertFalse(launch.call_args.kwargs.get("prevent_thread_lock", False))

    def test_zerogpu_startup_probe_is_registered_but_not_invoked(self):
        source = Path(gradio_server.__file__).read_text(encoding="utf-8")
        module = ast.parse(source)
        probe = next(
            node for node in ast.walk(module)
            if isinstance(node, ast.FunctionDef) and node.name == "_zerogpu_startup_probe"
        )
        decorator = probe.decorator_list[0]
        self.assertIsInstance(decorator, ast.Call)
        self.assertEqual(decorator.func.attr, "GPU")
        duration = next(arg.value for arg in decorator.keywords if arg.arg == "duration")
        self.assertEqual(ast.literal_eval(duration), 1)
        self.assertIn("return None", ast.unparse(probe))

    def test_status_reports_only_presence_and_unconfigured_auth(self):
        with patch.dict(os.environ, {"MLGUARD_REQUIRE_AUTH": "1", "MLGUARD_INFERENCE": "adaption"}, clear=False):
            os.environ.pop("MLGUARD_ACCESS_TOKEN", None)
            os.environ.pop("ADAPTION_API_KEY", None)
            status = gradio_server.status_endpoint()
        self.assertFalse(status["available"])
        self.assertTrue(status["auth_required"])
        self.assertNotIn("ADAPTION_API_KEY", json.dumps(status))
        self.assertNotIn("MLGUARD_ACCESS_TOKEN", json.dumps(status))

    def test_fixed_demo_validates_without_calling_inference(self):
        with patch.object(audit_service, "_make_pipeline", side_effect=AssertionError("demo must not infer")):
            demo = gradio_server.demo_endpoint()
        self.assertEqual(demo["mode"], "demo")
        self.assertEqual(validate_result(demo["result"]), {"issues": ["TARGET_LEAKAGE"], "metric_checks": []})

    def test_unauthenticated_direct_live_audit_is_blocked(self):
        with patch.dict(os.environ, {"MLGUARD_REQUIRE_AUTH": "1", "MLGUARD_ACCESS_TOKEN": self.TOKEN}, clear=False), \
                patch.object(audit_service, "_make_pipeline", side_effect=AssertionError("pipeline must not run")):
            response = gradio_server.audit_endpoint("experiment", "wrong-token", FakeRequest())
        self.assertEqual(response["http_status"], 401)
        self.assertEqual(response["body"]["code"], "AUTH_REQUIRED")

    def test_authenticated_audit_uses_mock_pipeline_and_validates_result(self):
        backend = FakeBackend()
        pipeline = MLGuardPipeline(backend)
        with patch.dict(os.environ, {"MLGUARD_REQUIRE_AUTH": "1", "MLGUARD_ACCESS_TOKEN": self.TOKEN}, clear=False), \
                patch.object(audit_service, "_make_pipeline", return_value=(pipeline, backend, "adaption")):
            response = gradio_server.audit_endpoint("A feature contains the target outcome.", self.TOKEN, FakeRequest())
        self.assertEqual(response["http_status"], 200)
        self.assertEqual(validate_result(response["body"]["result"])["issues"], ["TARGET_LEAKAGE"])
        self.assertNotIn(self.TOKEN, json.dumps(response))

    def test_rate_limit_and_missing_secrets(self):
        limiter = SlidingWindowRateLimiter(client_limit=1, global_limit=5)
        with patch.dict(os.environ, {"MLGUARD_REQUIRE_AUTH": "0", "MLGUARD_INFERENCE": "adaption"}, clear=False), \
                patch.object(audit_service, "AUDIT_LIMITER", limiter):
            os.environ.pop("ADAPTION_API_KEY", None)
            os.environ.pop("ADAPTION_MODEL", None)
            first = gradio_server.audit_endpoint("first", "", FakeRequest())
            second = gradio_server.audit_endpoint("second", "", FakeRequest())
        self.assertEqual(first["http_status"], 503)
        self.assertEqual(first["body"]["code"], "INFERENCE_UNAVAILABLE")
        self.assertEqual(second["http_status"], 429)
        self.assertGreaterEqual(second["retry_after"], 1)

    def test_provider_failure_redacts_secret_and_description(self):
        description = "PRIVATE-PATIENT-EXPERIMENT-821"

        class BrokenBackend:
            model = "qwen3.5-397b"
            last_metadata = {}

            def infer(self, _):
                raise AdaptionInferenceError(
                    "ADAPTION_RESPONSE_ERROR", "Sanitized provider failure.",
                    {"model_identifier": "qwen3.5-397b", "error_category": "ADAPTION_RESPONSE_ERROR",
                     "provider_error_message": "secret-value " + description},
                )

        backend = BrokenBackend()
        pipeline = MLGuardPipeline(backend)
        with patch.dict(os.environ, {"MLGUARD_REQUIRE_AUTH": "0", "ADAPTION_API_KEY": "secret-value"}, clear=False), \
                patch.object(audit_service, "_make_pipeline", return_value=(pipeline, backend, "adaption")), \
                self.assertLogs("mlguard.adaption", level="WARNING") as captured:
            response = gradio_server.audit_endpoint(description, "reviewer-secret", FakeRequest())
        combined = json.dumps(response) + "\n" + "\n".join(captured.output)
        self.assertEqual(response["http_status"], 502)
        self.assertNotIn("secret-value", combined)
        self.assertNotIn(description, combined)
        self.assertNotIn("reviewer-secret", combined)

    def test_incomplete_response_and_invalid_schema_are_rejected(self):
        class IncompleteBackend:
            model = "qwen3.5-397b"
            last_metadata = {"response_status": "incomplete", "incomplete_reason": "max_output_tokens"}

            def infer(self, _):
                raise AdaptionInferenceError(
                    "ADAPTION_INCOMPLETE_RESPONSE", "Partial provider output was discarded.",
                    {"response_status": "incomplete", "schema_validation_succeeded": False},
                )

        incomplete = IncompleteBackend()
        with patch.dict(os.environ, {"MLGUARD_REQUIRE_AUTH": "0", "MLGUARD_INFERENCE": "adaption"}, clear=False), \
                patch.object(audit_service, "_make_pipeline", return_value=(MLGuardPipeline(incomplete), incomplete, "adaption")):
            response = gradio_server.audit_endpoint("valid description", "", FakeRequest())
        self.assertEqual(response["http_status"], 502)
        self.assertEqual(response["body"]["code"], "ADAPTION_INCOMPLETE_RESPONSE")
        self.assertNotIn("issues", response["body"])

        class InvalidBackend:
            model = "qwen3.5-397b"
            last_metadata = {}

            def infer(self, _):
                return {"issues": ["NOT_A_LABEL"], "metric_checks": []}

        invalid = InvalidBackend()
        with patch.dict(os.environ, {"MLGUARD_REQUIRE_AUTH": "0", "MLGUARD_INFERENCE": "adaption"}, clear=False), \
                patch.object(audit_service, "_make_pipeline", return_value=(MLGuardPipeline(invalid), invalid, "adaption")):
            response = gradio_server.audit_endpoint("valid description", "", FakeRequest())
        self.assertEqual(response["http_status"], 502)
        self.assertNotIn("result", response["body"])


if __name__ == "__main__":
    unittest.main()