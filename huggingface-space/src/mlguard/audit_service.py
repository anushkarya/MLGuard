"""Shared, transport-independent services for local and Gradio web frontends."""
from __future__ import annotations

import hmac
import json
import logging
import os
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from collections.abc import Callable
from typing import Any

from . import config
from .config import InferenceConfigurationError
from .leak_hunter import (
    AdaptionInferenceBackend,
    AdaptionInferenceError,
    KeywordLeakHunter,
    sanitize_diagnostics,
)
from .together_backend import TogetherInferenceBackend
from .pipeline import InvalidModelOutputError, MLGuardPipeline
from .schema import validate_result
from .security import SlidingWindowRateLimiter

logger = logging.getLogger("mlguard.adaption")
MAX_DESCRIPTION_LENGTH = 20_000
AUDIT_LIMITER = SlidingWindowRateLimiter.from_environment()
DEMO_DESCRIPTION = (
    "A binary classification model predicts whether a patient will develop a condition. "
    "The dataset contains a feature called diagnosis_confirmed, which is recorded only "
    "after the patient's outcome is known. The dataset is randomly split into training "
    "and test sets. The model reports 98% accuracy."
)
DEMO_RESULT = {"issues": ["TARGET_LEAKAGE"], "metric_checks": []}


@dataclass(frozen=True)
class AuditReply:
    """HTTP-like result envelope shared by the local and Gradio transports."""

    status: int
    body: dict[str, Any]
    retry_after: int | None = None


def auth_required() -> bool:
    return os.getenv("MLGUARD_REQUIRE_AUTH", "").strip().lower() in {"1", "true", "yes", "on"}


def auth_configured() -> bool:
    return len(os.getenv("MLGUARD_ACCESS_TOKEN", "")) >= 32


def live_status() -> dict[str, Any]:
    try:
        mode = config.resolve_inference_mode()
        model = (os.getenv("ADAPTION_MODEL") if mode == "adaption" else os.getenv("MLGUARD_MODEL") if mode == "together" else None)
        available, error = True, None
    except InferenceConfigurationError:
        mode, model, available = "unavailable", None, False
        error = "Live inference is unavailable because deployment configuration is incomplete."

    needs_auth = auth_required()
    if needs_auth and not auth_configured():
        available = False
        error = "Live audit access is unavailable because deployment access is not configured."
    return {
        "mode": mode,
        "model": model,
        "available": available,
        "auth_required": needs_auth,
        "demo_available": True,
        "error": error,
    }


def demo_payload() -> dict[str, Any]:
    return {
        "reference": "DEMO-TARGET-LEAKAGE",
        "mode": "demo",
        "model": None,
        "description": DEMO_DESCRIPTION,
        "result": validate_result(dict(DEMO_RESULT)),
    }


def _make_pipeline():
    mode = config.resolve_inference_mode()
    backend = (AdaptionInferenceBackend() if mode == "adaption" else TogetherInferenceBackend() if mode == "together" else KeywordLeakHunter())
    return MLGuardPipeline(backend), backend, mode


def authorize_audit(
    access_token: str | None,
    client_id: str,
    *,
    limiter: SlidingWindowRateLimiter | None = None,
) -> AuditReply | None:
    """Apply the shared rate limit and reviewer-token gate before reading input."""
    limiter = limiter or AUDIT_LIMITER
    allowed, retry_after = limiter.allow(client_id or "unknown")
    if not allowed:
        return AuditReply(429, {
            "code": "RATE_LIMITED",
            "error": "Audit request limit reached. Please try again later.",
        }, retry_after=retry_after)

    if auth_required():
        expected = os.getenv("MLGUARD_ACCESS_TOKEN", "")
        if not auth_configured():
            return AuditReply(503, {
                "code": "ACCESS_AUTH_NOT_CONFIGURED",
                "error": "Live audit access is not configured.",
            })
        supplied = access_token if isinstance(access_token, str) else ""
        if not hmac.compare_digest(supplied.encode("utf-8"), expected.encode("utf-8")):
            return AuditReply(401, {
                "code": "AUTH_REQUIRED",
                "error": "A valid audit access token is required.",
            })
    return None


def analyze_description(description: str, *, pipeline_factory: Callable[[], Any] | None = None) -> AuditReply:
    """Run the existing pipeline and return schema-valid, sanitized service data."""
    if not isinstance(description, str) or not description.strip():
        return AuditReply(400, {"error": "Enter an experiment description."})
    if len(description) > MAX_DESCRIPTION_LENGTH:
        return AuditReply(413, {"error": "Description must be 20,000 characters or fewer."})

    try:
        pipeline, backend, mode = (pipeline_factory or _make_pipeline)()
        result = validate_result(pipeline.analyze(description))
        metadata = backend.last_metadata if mode in {"adaption", "together"} else {
            "response_status": "local", "latency_ms": None, "token_usage": None,
        }
        body = {
            "reference": "AUD-" + uuid.uuid4().hex[:8].upper(),
            "created_at": datetime.now(timezone.utc).isoformat(),
            "mode": mode,
            "model": getattr(backend, "model", None),
            "inference": metadata,
            "description": description,
            "result": result,
        }
        return AuditReply(200, body)
    except InferenceConfigurationError:
        return AuditReply(503, {
            "code": "INFERENCE_UNAVAILABLE",
            "error": "Live inference is unavailable. Check provider secrets and endpoint configuration.",
        })
    except AdaptionInferenceError as exc:
        provider_key = os.getenv("TOGETHER_API_KEY", "") if mode == "together" else os.getenv("ADAPTION_API_KEY", "")
        safe = sanitize_diagnostics(exc.diagnostics, provider_key, description)
        logger.warning("%s audit failed: %s", mode, json.dumps(safe, ensure_ascii=True, sort_keys=True))
        return AuditReply(502, {"code": exc.code, "error": exc.public_message})
    except (InvalidModelOutputError, RuntimeError, ValueError):
        return AuditReply(502, {
            "code": "INFERENCE_FAILED",
            "error": "Live inference failed or returned invalid output. No fallback was used.",
        })
    except Exception:
        return AuditReply(502, {
            "code": "INFERENCE_FAILED",
            "error": "Inference unavailable. Check server configuration; details are withheld.",
        })


def audit_experiment(
    description: str,
    access_token: str | None,
    client_id: str,
    *,
    limiter: SlidingWindowRateLimiter | None = None,
) -> AuditReply:
    """Authenticate, rate-limit, audit, and return only safe output data."""
    rejection = authorize_audit(access_token, client_id, limiter=limiter)
    return rejection or analyze_description(description)