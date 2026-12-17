import json
import os
import sys
import threading
import unittest
from unittest.mock import patch
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.error import HTTPError

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mlguard.server import Handler
from mlguard.config import ENV_FILE, PROJECT_ROOT, configuration_status
from mlguard.pipeline import MLGuardPipeline
from mlguard.leak_hunter import AdaptionInferenceError


class ApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mode_patch = patch.dict(os.environ, {"MLGUARD_INFERENCE": "rule_based", "MLGUARD_REQUIRE_AUTH": "false"})
        cls.mode_patch.start()
        cls.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        cls.thread = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.thread.start()
        cls.base = f"http://127.0.0.1:{cls.httpd.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown(); cls.httpd.server_close(); cls.thread.join()
        cls.mode_patch.stop()

    def post(self, body):
        request = Request(self.base + "/api/audit", data=json.dumps(body).encode(), headers={"Content-Type":"application/json"}, method="POST")
        try:
            response = urlopen(request)
        except HTTPError as exc:
            response = exc
        body = response.read()
        response.close()
        return response.status, json.loads(body)

    def test_submission_flow_and_metrics(self):
        status, data = self.post({"description":"The target outcome was included as a feature. TP=40, FP=10, FN=20, TN=30. Accuracy=0.50."})
        self.assertEqual(status, 200)
        self.assertIn("TARGET_LEAKAGE", data["result"]["issues"])
        self.assertEqual(data["result"]["metric_checks"][0]["field"], "accuracy")
        self.assertEqual(data["mode"], "rule_based")

    def test_status_reports_actual_selected_mode(self):
        self.assertEqual(json.loads(urlopen(self.base + "/api/status").read())["mode"], "rule_based")

    def test_adaption_api_error_returns_no_fallback(self):
        class BrokenAdapter:
            model = "qwen3.5-397b"
            last_metadata = {"error_category":"ADAPTION_PERMISSION_ERROR"}
            def infer(self, _):
                raise AdaptionInferenceError("ADAPTION_PERMISSION_ERROR", "Permission denied.",
                                             {"model_identifier":"qwen3.5-397b","error_category":"ADAPTION_PERMISSION_ERROR",
                                              "provider_error_message":"detail test-secret-key PATIENT-PRIVATE-EXPERIMENT",
                                              "response_object_received":True})
        backend = BrokenAdapter()
        with patch("mlguard.server.create_pipeline", return_value=(MLGuardPipeline(backend), backend, "adaption")):
            with patch.dict(os.environ, {"ADAPTION_API_KEY":"test-secret-key"}):
                with self.assertLogs("mlguard.adaption", level="WARNING") as captured:
                    status, result = self.post({"description": "PATIENT-PRIVATE-EXPERIMENT"})
        self.assertEqual(status, 502)
        self.assertEqual(result["code"], "ADAPTION_PERMISSION_ERROR")
        self.assertEqual(result["error"], "Permission denied.")
        combined = json.dumps(result) + "\n" + "\n".join(captured.output)
        self.assertNotIn("test-secret-key", combined)
        self.assertNotIn("PATIENT-PRIVATE-EXPERIMENT", combined)

    def test_frontend_displays_sanitized_error_code(self):
        app_js = (Path(__file__).resolve().parents[1] / "web" / "app.js").read_text(encoding="utf-8")
        self.assertIn("body.code", app_js)

    def test_empty_input_rejected(self):
        status, _ = self.post({"description":"  "})
        self.assertEqual(status, 400)

    def test_static_app_served(self):
        self.assertIn(b"TRUST NOTHING", urlopen(self.base + "/").read())

    def test_configuration_diagnostics_are_presence_only(self):
        status = configuration_status()
        self.assertEqual(set(status), {"api_key_present", "model_present"})
        self.assertTrue(all(type(value) is bool for value in status.values()))
        self.assertEqual(ENV_FILE, PROJECT_ROOT / ".env")


if __name__ == "__main__": unittest.main()