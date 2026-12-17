"""HTTP and unit tests for the public Space access controls."""
from __future__ import annotations

import json
import os
import sys
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mlguard import server
from mlguard.pipeline import MLGuardPipeline
from mlguard.security import SlidingWindowRateLimiter
from mlguard.schema import validate_result


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


class RateLimiterTests(unittest.TestCase):
    def test_client_and_global_sliding_windows(self):
        clock = FakeClock()
        limiter = SlidingWindowRateLimiter(2, 10, 3, 60, clock=clock)
        self.assertEqual(limiter.allow("client-a"), (True, 0))
        self.assertEqual(limiter.allow("client-a"), (True, 0))
        allowed, wait = limiter.allow("client-a")
        self.assertFalse(allowed)
        self.assertEqual(wait, 10)
        self.assertEqual(limiter.allow("client-b"), (True, 0))
        allowed, wait = limiter.allow("client-c")
        self.assertFalse(allowed)
        self.assertEqual(wait, 60)
        clock.advance(11)
        allowed, wait = limiter.allow("client-a")
        self.assertFalse(allowed)
        self.assertEqual(wait, 49)
        clock.advance(50)
        self.assertEqual(limiter.allow("client-a"), (True, 0))

    def test_client_cache_is_bounded(self):
        limiter = SlidingWindowRateLimiter(1, 60, 10, 60, max_clients=2)
        limiter.allow("a")
        limiter.allow("b")
        limiter.allow("c")
        self.assertLessEqual(len(limiter._client_events), 2)


class PublicAccessHttpTests(unittest.TestCase):
    ACCESS_TOKEN = "test-space-access-token-0123456789abcdef"

    @classmethod
    def setUpClass(cls):
        cls.httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
        cls.thread = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.thread.start()
        cls.base = f"http://127.0.0.1:{cls.httpd.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()
        cls.thread.join()

    def setUp(self):
        self.limiter_patch = patch.object(server, "AUDIT_LIMITER", SlidingWindowRateLimiter())
        self.limiter_patch.start()

    def tearDown(self):
        self.limiter_patch.stop()

    def request(self, path, method="GET", body=None, headers=None):
        data = None if body is None else json.dumps(body).encode("utf-8")
        request = Request(self.base + path, data=data, headers=headers or {}, method=method)
        try:
            response = urlopen(request)
        except HTTPError as exc:
            response = exc
        raw = response.read()
        parsed = json.loads(raw) if response.headers.get_content_type() == "application/json" else raw
        response.close()
        return response.status, parsed, response.headers

    def post_audit(self, headers=None):
        return self.request("/api/audit", "POST", {"description": "Target outcome was included as a feature."},
                            {"Content-Type": "application/json", **(headers or {})})

    def test_unauthorized_audit_is_rejected_before_pipeline(self):
        env = {"MLGUARD_REQUIRE_AUTH": "true", "MLGUARD_ACCESS_TOKEN": self.ACCESS_TOKEN}
        with patch.dict(os.environ, env, clear=False):
            with patch("mlguard.server.create_pipeline", side_effect=AssertionError("pipeline must not run")):
                status, payload, _ = self.post_audit()
        self.assertEqual(status, 401)
        self.assertEqual(payload["code"], "AUTH_REQUIRED")

    def test_valid_access_token_allows_audit(self):
        class FakeBackend:
            model = "qwen3.5-397b"
            last_metadata = {"response_status": "completed"}

            def infer(self, _description):
                return {"issues": ["TARGET_LEAKAGE"], "metric_checks": []}

        backend = FakeBackend()
        env = {"MLGUARD_REQUIRE_AUTH": "true", "MLGUARD_ACCESS_TOKEN": self.ACCESS_TOKEN}
        with patch.dict(os.environ, env, clear=False), patch(
            "mlguard.server.create_pipeline", return_value=(MLGuardPipeline(backend), backend, "adaption")
        ):
            status, payload, _ = self.post_audit({"Authorization": f"Bearer {self.ACCESS_TOKEN}"})
        self.assertEqual(status, 200)
        self.assertEqual(validate_result(payload["result"])["issues"], ["TARGET_LEAKAGE"])
        self.assertNotIn(self.ACCESS_TOKEN, json.dumps(payload))

    def test_http_rate_limit_returns_retry_after(self):
        limiter = SlidingWindowRateLimiter(client_limit=1, client_window_seconds=60,
                                           global_limit=5, global_window_seconds=60)
        with patch.object(server, "AUDIT_LIMITER", limiter), patch.dict(
            os.environ, {"MLGUARD_REQUIRE_AUTH": "false", "MLGUARD_INFERENCE": "rule_based"}, clear=False
        ):
            first_status, _, _ = self.post_audit()
            second_status, payload, headers = self.post_audit()
        self.assertEqual(first_status, 200)
        self.assertEqual(second_status, 429)
        self.assertEqual(payload["code"], "RATE_LIMITED")
        self.assertGreaterEqual(int(headers["Retry-After"]), 1)

    def test_public_demo_is_precomputed_schema_valid_and_never_calls_pipeline(self):
        with patch("mlguard.server.create_pipeline", side_effect=AssertionError("demo must not infer")):
            status, payload, _ = self.request("/api/demo")
        self.assertEqual(status, 200)
        self.assertEqual(payload["mode"], "demo")
        self.assertEqual(validate_result(payload["result"]), {"issues": ["TARGET_LEAKAGE"], "metric_checks": []})

    def test_health_and_status_do_not_disclose_credentials(self):
        api_secret = "test-adaption-secret-value"
        access_secret = "test-space-access-secret"
        env = {"MLGUARD_REQUIRE_AUTH": "true", "MLGUARD_ACCESS_TOKEN": access_secret,
               "MLGUARD_INFERENCE": "rule_based", "ADAPTION_API_KEY": api_secret}
        with patch.dict(os.environ, env, clear=False):
            health_status, health, _ = self.request("/health")
            api_health_status, api_health, _ = self.request("/api/health")
            status, status_payload, _ = self.request("/api/status")
        combined = json.dumps([health, api_health, status_payload])
        self.assertEqual(health_status, 200)
        self.assertEqual(api_health_status, 200)
        self.assertEqual(status, 200)
        self.assertNotIn(api_secret, combined)
        self.assertNotIn(access_secret, combined)
        self.assertNotIn("ADAPTION_API_KEY", combined)
        self.assertNotIn("MLGUARD_ACCESS_TOKEN", combined)
        self.assertTrue(status_payload["auth_required"])

    def test_missing_live_secrets_are_reported_without_fallback(self):
        env = {"MLGUARD_REQUIRE_AUTH": "true", "MLGUARD_ACCESS_TOKEN": self.ACCESS_TOKEN,
               "MLGUARD_INFERENCE": "adaption", "ADAPTION_API_KEY": "", "ADAPTION_MODEL": ""}
        with patch.dict(os.environ, env, clear=False):
            os.environ.pop("ADAPTION_API_KEY", None)
            os.environ.pop("ADAPTION_MODEL", None)
            status, status_payload, _ = self.request("/api/status")
            post_status, post_payload, _ = self.post_audit({"Authorization": f"Bearer {self.ACCESS_TOKEN}"})
        self.assertEqual(status, 200)
        self.assertFalse(status_payload["available"])
        self.assertEqual(status_payload["mode"], "unavailable")
        self.assertEqual(post_status, 503)
        self.assertEqual(post_payload["code"], "INFERENCE_UNAVAILABLE")
        self.assertNotIn("ADAPTION_API_KEY", json.dumps(status_payload) + json.dumps(post_payload))

    def test_missing_reviewer_secret_disables_live_audits_but_not_demo(self):
        with patch.dict(os.environ, {"MLGUARD_REQUIRE_AUTH": "true", "MLGUARD_INFERENCE": "rule_based"}, clear=False):
            os.environ.pop("MLGUARD_ACCESS_TOKEN", None)
            status, status_payload, _ = self.request("/api/status")
            with patch("mlguard.server.create_pipeline", side_effect=AssertionError("live pipeline must not run")):
                post_status, post_payload, _ = self.post_audit()
            demo_status, demo_payload, _ = self.request("/api/demo")
        self.assertEqual(status, 200)
        self.assertTrue(status_payload["auth_required"])
        self.assertFalse(status_payload["available"])
        self.assertEqual(post_status, 503)
        self.assertEqual(post_payload["code"], "ACCESS_AUTH_NOT_CONFIGURED")
        self.assertEqual(demo_status, 200)
        self.assertEqual(demo_payload["mode"], "demo")

    def test_short_reviewer_secret_is_rejected(self):
        with patch.dict(os.environ, {"MLGUARD_REQUIRE_AUTH": "true", "MLGUARD_ACCESS_TOKEN": "too-short",
                                     "MLGUARD_INFERENCE": "rule_based"}, clear=False):
            status, status_payload, _ = self.request("/api/status")
            post_status, post_payload, _ = self.post_audit({"Authorization": "Bearer too-short"})
        self.assertEqual(status, 200)
        self.assertFalse(status_payload["available"])
        self.assertEqual(post_status, 503)
        self.assertEqual(post_payload["code"], "ACCESS_AUTH_NOT_CONFIGURED")

    def test_frontend_sends_separate_access_token_and_labels_demo(self):
        web = Path(__file__).resolve().parents[1] / "web"
        app = (web / "app.js").read_text(encoding="utf-8")
        html = (web / "index.html").read_text(encoding="utf-8")
        self.assertIn("@gradio/client@2.7.2", app)
        self.assertIn("callGradioApi('audit', [description, accessToken])", app)
        self.assertIn("callGradioApi('demo')", app)
        self.assertIn("PUBLIC SAMPLE · NO LIVE INFERENCE", html)
        self.assertIn("PRECOMPUTED DEMO RESULT", html)
        self.assertNotIn("ADAPTION_API_KEY", app + html)


if __name__ == "__main__":
    unittest.main()