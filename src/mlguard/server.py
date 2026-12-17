"""Local standard-library HTTP API and static frontend server."""
from __future__ import annotations

import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from . import config
from .config import InferenceConfigurationError
from .audit_service import (
    AUDIT_LIMITER,
    analyze_description,
    _make_pipeline,
    auth_configured,
    auth_required,
    authorize_audit,
    demo_payload,
    live_status,
)

ROOT = Path(__file__).resolve().parents[2]
WEB = ROOT / "web"
MAX_BODY = 100_000


def create_pipeline():
    """Compatibility wrapper for local callers; pipeline selection lives in the shared service."""
    return _make_pipeline()


class Handler(BaseHTTPRequestHandler):
    server_version = "MLGuard/1.0"

    def _send(self, status: int, body: bytes, content_type: str, headers: dict[str, str] | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Content-Security-Policy", "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'; base-uri 'self'; form-action 'self'")
        for name, value in (headers or {}).items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        route = urlparse(self.path).path
        if route in {"/health", "/api/health"}:
            return self._send(200, b'{"status":"ok"}', "application/json")
        if route == "/api/status":
            return self._send(200, json.dumps(live_status()).encode(), "application/json")
        if route == "/api/demo":
            return self._send(200, json.dumps(demo_payload(), ensure_ascii=True).encode(), "application/json")
        file = "index.html" if route in ("/", "/index.html") else route.lstrip("/")
        target = (WEB / file).resolve()
        if WEB.resolve() not in target.parents and target != WEB.resolve():
            return self._send(404, b"Not found", "text/plain")
        if not target.is_file():
            return self._send(404, b"Not found", "text/plain")
        mime = "text/html; charset=utf-8" if target.suffix == ".html" else "text/css; charset=utf-8" if target.suffix == ".css" else "application/javascript; charset=utf-8"
        return self._send(200, target.read_bytes(), mime)

    def do_POST(self):
        if urlparse(self.path).path != "/api/audit":
            return self._send(404, b'{"error":"Not found"}', "application/json")
        scheme, separator, supplied = self.headers.get("Authorization", "").partition(" ")
        access_token = supplied if separator and scheme.lower() == "bearer" else None
        rejection = authorize_audit(access_token, self.client_address[0], limiter=AUDIT_LIMITER)
        if rejection is not None:
            headers = {"Retry-After": str(rejection.retry_after)} if rejection.retry_after is not None else None
            return self._send(rejection.status, json.dumps(rejection.body).encode(), "application/json", headers)
        try:
            content_length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            return self._send(400, b'{"error":"Content-Length must be a valid integer."}', "application/json")
        if content_length < 0:
            return self._send(400, b'{"error":"Invalid request length."}', "application/json")
        if content_length > MAX_BODY:
            return self._send(413, b'{"error":"Description too large"}', "application/json")
        try:
            request = json.loads(self.rfile.read(content_length))
            description = request.get("description") if isinstance(request, dict) else None
            reply = analyze_description(description, pipeline_factory=create_pipeline)
            return self._send(reply.status, json.dumps(reply.body).encode(), "application/json")
        except (json.JSONDecodeError, UnicodeDecodeError):
            return self._send(400, b'{"error":"Request body must be valid JSON."}', "application/json")

    def log_message(self, fmt, *args):
        # Avoid logging request content (which may include sensitive experiment data).
        super().log_message(fmt, *args)


def main():
    host = os.getenv("MLGUARD_HOST", "127.0.0.1")
    port = int(os.getenv("MLGUARD_PORT", "8000"))
    httpd = ThreadingHTTPServer((host, port), Handler)
    present = config.configuration_status()
    print("Adaption configuration: " + json.dumps(present))
    if auth_required():
        print("Audit access gate: " + ("configured" if auth_configured() else "required but not configured"))
    else:
        print("Audit access gate: disabled (local development configuration)")
    try:
        mode = config.resolve_inference_mode()
        print(f"MLGuard running at http://{host}:{port} ({mode} mode)")
    except InferenceConfigurationError as exc:
        print(f"CONFIGURATION ERROR: {exc}")
        print(f"MLGuard running at http://{host}:{port} (unavailable mode)")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()