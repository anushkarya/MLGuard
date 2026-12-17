"""Explicit Together-hosted inference backend for MLGuard.

MLGUARD_MODEL must identify a deployed OpenAI-compatible endpoint. It is not
the Hugging Face adapter repository ID. This client never deploys or loads
adapter weights itself and never falls back to another backend on failure.
"""
from __future__ import annotations

import json
import os
import re
import time
from typing import Any

from .leak_hunter import (
    AdaptionInferenceError,
    _clean_diagnostic_text,
    _provider_error_message,
)
from .schema import validate_result

TRAINING_COMPATIBLE_INSTRUCTION = (
    "You are an ML experiment integrity auditor. Identify supported "
    "methodological issues and reported metric inconsistencies. "
    "Use only these issue labels: TARGET_LEAKAGE, PREPROCESSING_LEAKAGE, "
    "TEMPORAL_LEAKAGE, DUPLICATE_CONTAMINATION, INVALID_SPLIT. "
    "Return valid JSON only with keys issues and metric_checks. "
    "If no issue is present, use empty arrays. Do not include markdown."
)


def _extract_json_object(raw: str) -> dict[str, Any]:
    """Parse one JSON object, tolerating Qwen reasoning tags and code fences."""
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("empty model output")
    cleaned = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL)
    cleaned = cleaned.replace("```json", "").replace("```", "").strip()
    start = cleaned.find("{")
    if start < 0:
        raise ValueError("no JSON object in model output")
    parsed, consumed = json.JSONDecoder().raw_decode(cleaned[start:])
    if cleaned[start + consumed:].strip() or not isinstance(parsed, dict):
        raise ValueError("model output must contain one JSON object only")
    return parsed


class TogetherInferenceBackend:
    """Call a deployed Together endpoint; never silently substitute another model."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        timeout: float = 45.0,
        client: Any | None = None,
    ) -> None:
        self.api_key = api_key or os.environ.get("TOGETHER_API_KEY")
        self.model = model or os.environ.get("MLGUARD_MODEL")
        self.timeout = timeout
        self._client = client
        self.last_metadata: dict[str, Any] = self._new_diagnostics()
        if not self.api_key and self._client is None:
            raise RuntimeError("TOGETHER_API_KEY is not set")
        if not self.model:
            raise RuntimeError("MLGUARD_MODEL is not set to the deployed endpoint identifier")

    def _new_diagnostics(self) -> dict[str, Any]:
        return {
            "model_identifier": _clean_diagnostic_text(
                getattr(self, "model", None), getattr(self, "api_key", "") or ""
            ) or None,
            "error_category": None,
            "provider_error_type": None,
            "provider_error_message": None,
            "response_status": None,
            "request_latency_ms": None,
            "token_usage": None,
            "json_parsing_succeeded": False,
            "schema_validation_succeeded": None,
        }

    def infer(self, experiment: str) -> dict[str, Any]:
        self.last_metadata = self._new_diagnostics()
        started = time.perf_counter()
        try:
            client = self._client
            if client is None:
                from together import Together
                client = Together(api_key=self.api_key, timeout=self.timeout)
            response = client.chat.completions.create(
                model=self.model,
                messages=[{
                    "role": "user",
                    "content": TRAINING_COMPATIBLE_INSTRUCTION
                    + "\\n\\nExperiment:\\n" + experiment.strip(),
                }],
                temperature=0,
                max_tokens=600,
            )
            self.last_metadata["response_status"] = "received"
            usage = getattr(response, "usage", None)
            if usage is not None:
                self.last_metadata["token_usage"] = {
                    "input_tokens": getattr(usage, "prompt_tokens", None),
                    "output_tokens": getattr(usage, "completion_tokens", None),
                    "total_tokens": getattr(usage, "total_tokens", None),
                }
            content = response.choices[0].message.content
            parsed = _extract_json_object(content)
            self.last_metadata["json_parsing_succeeded"] = True

            if set(parsed) != {"issues", "metric_checks"}:
                raise ValueError("model output must contain exactly issues and metric_checks")
            issues = parsed.get("issues")
            allowed = {
                "TARGET_LEAKAGE", "PREPROCESSING_LEAKAGE", "TEMPORAL_LEAKAGE",
                "DUPLICATE_CONTAMINATION", "INVALID_SPLIT",
            }
            if not isinstance(issues, list) or any(
                not isinstance(item, str) or item not in allowed for item in issues
            ):
                raise ValueError("issues must contain only canonical issue labels")

            # MetricMedic alone performs arithmetic using the explicit confusion matrix.
            result = validate_result({
                "issues": list(dict.fromkeys(issues)),
                "metric_checks": [],
            })
            self.last_metadata["schema_validation_succeeded"] = True
            self.last_metadata["request_latency_ms"] = round(
                (time.perf_counter() - started) * 1000, 1
            )
            return result
        except Exception as exc:
            status = getattr(exc, "status_code", None)
            category = (
                "HOSTED_AUTH_ERROR" if status == 401 else
                "HOSTED_PERMISSION_ERROR" if status == 403 else
                "HOSTED_SCHEMA_ERROR" if isinstance(exc, ValueError) else
                "HOSTED_RESPONSE_ERROR" if isinstance(exc, (IndexError, AttributeError)) else
                "HOSTED_REQUEST_ERROR"
            )
            self.last_metadata.update({
                "response_status": status if status is not None else self.last_metadata.get("response_status"),
                "request_latency_ms": round((time.perf_counter() - started) * 1000, 1),
                "error_category": category,
                "provider_error_type": type(exc).__name__,
                "provider_error_message": _clean_diagnostic_text(
                    _provider_error_message(exc, self.api_key or "", experiment),
                    self.api_key or "", experiment,
                ),
                "schema_validation_succeeded": False if isinstance(exc, ValueError) else None,
            })
            public = {
                "HOSTED_AUTH_ERROR": "Hosted model authentication failed. Check the configured inference API key.",
                "HOSTED_PERMISSION_ERROR": "The hosted model endpoint denied access.",
                "HOSTED_SCHEMA_ERROR": "The hosted model returned output that did not match MLGuard's canonical schema.",
                "HOSTED_RESPONSE_ERROR": "The hosted model returned an empty or unusable response.",
                "HOSTED_REQUEST_ERROR": "The hosted model request failed. Check endpoint deployment and configuration.",
            }[category]
            raise AdaptionInferenceError(category, public, dict(self.last_metadata)) from None
