"""Gradio Server Mode adapter for MLGuard's existing static UI and API."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
# MLGuard serves its own HTML at "/". On Hugging Face, Gradio may enable its
# Node SSR proxy by default; SSR does not support this custom root route and
# can prevent the Space's health check from reaching the app. Keep Server Mode
# on the direct Python listener, as required for custom Server routes.
os.environ["GRADIO_SSR_MODE"] = "false"

import gradio as gr
from fastapi.responses import FileResponse

# ZeroGPU rejects a Space at startup unless it discovers at least one
# @spaces.GPU-decorated function, even when an app's real inference is remote
# and never needs a local GPU. This registered probe is deliberately unused;
# ZeroGPU allocates hardware only if the decorated function is called.
try:
    import spaces
except ImportError:  # Local and non-ZeroGPU installs do not need this package.
    spaces = None

if spaces is not None:
    @spaces.GPU(duration=1)
    def _zerogpu_startup_probe() -> None:
        """Uncalled ZeroGPU compatibility probe; it performs no work."""
        return None

from . import config
from .audit_service import audit_experiment, demo_payload, live_status

ROOT = Path(__file__).resolve().parents[2]
WEB = ROOT / "web"
ASSETS = {
    "/styles.css": (WEB / "styles.css", "text/css"),
    "/app.js": (WEB / "app.js", "application/javascript"),
}
app = gr.Server(
    title="MLGuard",
    summary="Methodology review and deterministic metric verification.",
    version="1.0.0",
    openapi_url=None,
)


@app.middleware("http")
async def add_security_headers(request, call_next):
    response = await call_next(request)
    response.headers["Cache-Control"] = "no-store"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "no-referrer"
    # Permit HF's Space iframe, the pinned Gradio client module, and the
    # existing Google Fonts used by the visual design. Do not block ZeroGPU's
    # iframe authentication by setting X-Frame-Options: DENY.
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; script-src 'self' https://cdn.jsdelivr.net; "
        "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; "
        "font-src 'self' https://fonts.gstatic.com data:; img-src 'self' data:; "
        "connect-src 'self'; frame-ancestors https://huggingface.co https://*.hf.space; "
        "base-uri 'self'; form-action 'self'"
    )
    return response


@app.get("/", include_in_schema=False)
def homepage():
    return FileResponse(WEB / "index.html", media_type="text/html")


@app.get("/styles.css", include_in_schema=False)
def styles():
    return FileResponse(ASSETS["/styles.css"][0], media_type=ASSETS["/styles.css"][1])


@app.get("/app.js", include_in_schema=False)
def javascript():
    return FileResponse(ASSETS["/app.js"][0], media_type=ASSETS["/app.js"][1])


@app.get("/health", include_in_schema=False)
def health():
    return {"status": "ok"}


def status_endpoint() -> dict[str, Any]:
    """Presence-only runtime status; never return credential values."""
    return live_status()


def demo_endpoint() -> dict[str, Any]:
    """Return fixed schema-validated sample output without invoking inference."""
    return demo_payload()


def audit_endpoint(description: str, access_token: str, request: gr.Request) -> dict[str, Any]:
    """Run the audit service; all auth and rate checks happen server-side."""
    client = getattr(request, "client", None)
    client_id = getattr(client, "host", None) or "unknown"
    reply = audit_experiment(description, access_token, client_id)
    return {"http_status": reply.status, "body": reply.body, "retry_after": reply.retry_after}


# Keep these APIs callable by the browser client (required for ZeroGPU's
# forwarded Space-auth headers) but out of the published API index. Endpoint
# visibility is not authorization: audit_endpoint always checks the reviewer
# token and the shared process limiter.
app.api(name="status", api_visibility="undocumented")(status_endpoint)
app.api(name="demo", api_visibility="undocumented")(demo_endpoint)
app.api(name="audit", api_visibility="undocumented", concurrency_limit=2, time_limit=60)(audit_endpoint)


def main() -> None:
    # The hosted entrypoint is fail-closed even if Space Variables are incomplete.
    os.environ.setdefault("MLGUARD_REQUIRE_AUTH", "1")
    present = config.configuration_status()
    print("Adaption configuration: " + str(present))
    status = live_status()
    print("MLGuard Gradio Server Mode: " + ("live configured" if status["available"] else "live unavailable; precomputed demo available"))
    app.launch(
        server_name=os.getenv("GRADIO_SERVER_NAME", "0.0.0.0"),
        server_port=int(os.getenv("GRADIO_SERVER_PORT", "7860")),
        ssr_mode=False,
        share=False,
        show_error=False,
        debug=False,
        run_history=False,
        footer_links=["gradio"],
    )