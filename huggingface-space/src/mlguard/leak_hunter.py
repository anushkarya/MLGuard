"""LeakHunter inference interface and a lightweight local demonstration backend."""
from __future__ import annotations

import re
import json
import os
import time
from typing import Any, Mapping, Protocol

from . import config as _config  # Loads the project .env before adapter configuration is read.
from .schema import validate_result


class InferenceBackend(Protocol):
    """Adapter contract for an inference service or local model."""

    def infer(self, experiment: str) -> Mapping[str, Any] | str: ...


class AdaptionInferenceError(RuntimeError):
    """Safe, structured diagnostic for Adaption/provider/response failures."""

    def __init__(self, code: str, message: str, diagnostics: dict[str, Any]):
        super().__init__(message)
        self.code = code
        self.public_message = message
        self.diagnostics = diagnostics


def _clean_diagnostic_text(value: Any, api_key: str, experiment: str = "") -> str:
    text = str(value or "")
    if api_key:
        text = text.replace(api_key, "[REDACTED]")
    if experiment:
        text = text.replace(experiment, "[EXPERIMENT REDACTED]")
        # A provider may echo only fragments, so redact experiment tokens too.
        words = {word for word in re.findall(r"[A-Za-z0-9_]{3,}", experiment)}
        for word in sorted(words, key=len, reverse=True):
            text = re.sub(rf"(?i)\b{re.escape(word)}\b", "[REDACTED]", text)
    text = re.sub(r"(?i)(authorization\s*[:=]\s*bearer\s+)\S+", r"\1[REDACTED]", text)
    text = re.sub(r"(?i)(api[_ -]?key\s*[:=]\s*)\S+", r"\1[REDACTED]", text)
    text = re.sub(r"\bpt_(?:live|test)_[A-Za-z0-9_-]+", "[REDACTED]", text)
    return text[:500]


def sanitize_diagnostics(diagnostics: Mapping[str, Any], api_key: str = "", experiment: str = "") -> dict[str, Any]:
    """Allowlist-safe diagnostics for server logs; no request/response bodies."""
    safe: dict[str, Any] = {}
    for key in ("model_identifier", "error_category", "provider_error_type", "provider_error_message"):
        value = diagnostics.get(key)
        safe[key] = _clean_diagnostic_text(value, api_key, experiment) if value is not None else None
    for key in ("upstream_http_status", "response_status", "incomplete_reason", "response_object_received", "output_extraction_succeeded",
                "json_parsing_succeeded", "schema_validation_succeeded", "request_latency_ms", "token_usage"):
        value = diagnostics.get(key)
        if key == "token_usage" and isinstance(value, dict):
            safe[key] = {name: number for name, number in value.items()
                         if name in {"input_tokens", "output_tokens", "total_tokens"}
                         and isinstance(number, int) and not isinstance(number, bool)}
        elif key == "response_status" and isinstance(value, str):
            safe[key] = value[:32]
        elif key == "incomplete_reason" and isinstance(value, str):
            safe[key] = _clean_diagnostic_text(value, api_key, experiment)[:80]
        else:
            safe[key] = value if isinstance(value, (int, float, bool)) or value is None else None
    return safe


def _provider_error_message(exc: Exception, api_key: str, experiment: str) -> str:
    # Never stringify or log the SDK exception: its repr can contain the full body.
    body = getattr(exc, "body", None)
    candidate = None
    if isinstance(body, dict):
        candidate = body.get("message")
        if candidate is None and isinstance(body.get("error"), dict):
            candidate = body["error"].get("message")
    candidate = candidate or getattr(exc, "message", None)
    if not candidate:
        return "Provider request failed; diagnostic text unavailable."
    return _clean_diagnostic_text(candidate, api_key, experiment) or "Provider request failed."


class ModelInferenceBackend:
    """Wrap a callable that returns canonical JSON text or parsed JSON data."""

    def __init__(self, generate: Any) -> None:
        self.generate = generate

    def infer(self, experiment: str) -> Mapping[str, Any] | str:
        return self.generate(experiment)


class AdaptionInferenceBackend:
    """Adaption Responses API adapter; performs inference only when explicitly configured."""

    def __init__(self, api_key: str | None = None, model: str | None = None, timeout: float = 30.0) -> None:
        self.api_key = api_key or os.environ.get("ADAPTION_API_KEY")
        self.model = model or os.environ.get("ADAPTION_MODEL")
        self.timeout = timeout
        self.last_metadata: dict[str, Any] = self._new_diagnostics()
        if not self.api_key:
            raise RuntimeError("ADAPTION_API_KEY is not set")
        if not self.model:
            raise RuntimeError("ADAPTION_MODEL is not set (hosted model ID or stack/<slug>)")

    def _new_diagnostics(self) -> dict[str, Any]:
        return {
            "model_identifier": _clean_diagnostic_text(getattr(self, "model", None), getattr(self, "api_key", "") or "") or None,
            "error_category": None, "upstream_http_status": None,
            "provider_error_type": None, "provider_error_message": None,
            "incomplete_reason": None,
            "response_object_received": False, "output_extraction_succeeded": False,
            "json_parsing_succeeded": False, "schema_validation_succeeded": None,
            "request_latency_ms": None, "token_usage": None,
        }

    def _fail(self, code: str, diagnostic: str, error_type: str | None = None, experiment: str = "") -> AdaptionInferenceError:
        self.last_metadata.update({"error_category": code, "provider_error_type": error_type,
                                   "provider_error_message": _clean_diagnostic_text(diagnostic, self.api_key or "", experiment)})
        messages = {
            "ADAPTION_AUTH_ERROR": "Adaption authentication failed. Check the configured API key.",
            "ADAPTION_PERMISSION_ERROR": "Adaption denied permission for this model or request.",
            "ADAPTION_REQUEST_ERROR": "Adaption could not complete the request. See sanitized server diagnostics.",
            "ADAPTION_RESPONSE_ERROR": "Adaption returned an empty or unusable response.",
            "ADAPTION_INCOMPLETE_RESPONSE": "Adaption did not finish the response; partial output was discarded.",
            "ADAPTION_PARSE_ERROR": "Adaption returned text that is not valid JSON.",
            "ADAPTION_SCHEMA_ERROR": "Adaption output did not match the MLGuard schema.",
        }
        return AdaptionInferenceError(code, messages[code], dict(self.last_metadata))

    def infer(self, experiment: str) -> dict[str, Any]:
        self.last_metadata = self._new_diagnostics()
        started = time.perf_counter()
        try:
            from adaption import Adaption
            client = Adaption(api_key=self.api_key, timeout=self.timeout, max_retries=0)
        except Exception as exc:
            self.last_metadata["request_latency_ms"] = round((time.perf_counter() - started) * 1000, 1)
            raise self._fail("ADAPTION_REQUEST_ERROR", _provider_error_message(exc, self.api_key or "", experiment), type(exc).__name__, experiment) from None
        try:
            raw_response = client.responses.with_raw_response.create(
                model=self.model,
                instructions=("Audit the experiment. Return ONLY valid JSON with exactly this structure: "
                              '{"issues":[],"metric_checks":[]}. issues may contain only TARGET_LEAKAGE, '
                              "PREPROCESSING_LEAKAGE, TEMPORAL_LEAKAGE, DUPLICATE_CONTAMINATION, INVALID_SPLIT. "
                              "Use empty arrays if no issue is supported. Keep metric_checks empty; MetricMedic "
                              "calculates metrics. No markdown or prose."),
                input=experiment,
                temperature=0,
                max_output_tokens=1200,
                timeout=self.timeout,
                store=False,
            )
            http_status = getattr(raw_response, "status_code", None)
            self.last_metadata["upstream_http_status"] = http_status
            self.last_metadata["response_object_received"] = True
        except Exception as exc:
            status = getattr(exc, "status_code", None)
            self.last_metadata["upstream_http_status"] = status
            self.last_metadata["response_object_received"] = bool(status is not None or getattr(exc, "response", None) is not None)
            self.last_metadata["request_latency_ms"] = round((time.perf_counter() - started) * 1000, 1)
            code = "ADAPTION_AUTH_ERROR" if status == 401 else "ADAPTION_PERMISSION_ERROR" if status == 403 else "ADAPTION_REQUEST_ERROR"
            msg = _provider_error_message(exc, self.api_key or "", experiment)
            raise self._fail(code, msg, type(exc).__name__, experiment) from None
        try:
            response = raw_response.parse()
        except Exception as exc:
            self.last_metadata["request_latency_ms"] = round((time.perf_counter() - started) * 1000, 1)
            msg = _provider_error_message(exc, self.api_key or "", experiment)
            raise self._fail("ADAPTION_RESPONSE_ERROR", msg, type(exc).__name__, experiment) from None
        usage = getattr(response, "usage", None)
        incomplete_details = getattr(response, "incomplete_details", None)
        incomplete_reason = getattr(incomplete_details, "reason", None) if incomplete_details is not None else None
        self.last_metadata.update({
            "response_status": getattr(response, "status", None),
            "upstream_http_status": http_status,
            "response_object_received": True,
            "incomplete_reason": incomplete_reason,
            "request_latency_ms": round((time.perf_counter() - started) * 1000, 1),
            "token_usage": ({"input_tokens": getattr(usage, "input_tokens", None),
                             "output_tokens": getattr(usage, "output_tokens", None),
                             "total_tokens": getattr(usage, "total_tokens", None)} if usage else None),
        })
        response_state = getattr(response, "status", "completed")
        if response_state != "completed":
            provider_error = getattr(response, "error", None)
            if response_state == "incomplete":
                provider_message = f"Responses API returned incomplete status ({incomplete_reason or 'reason unavailable'})."
                raise self._fail("ADAPTION_INCOMPLETE_RESPONSE", provider_message, experiment=experiment)
            provider_message = getattr(provider_error, "message", None) or f"Responses API returned status {response_state}."
            raise self._fail("ADAPTION_RESPONSE_ERROR", provider_message,
                             type(provider_error).__name__ if provider_error is not None else None, experiment)
        try:
            text = response.output_text
            self.last_metadata["output_extraction_succeeded"] = isinstance(text, str)
        except Exception as exc:
            raise self._fail("ADAPTION_RESPONSE_ERROR", "Response object has no readable output_text field.", type(exc).__name__, experiment) from None
        if not isinstance(text, str) or not text.strip():
            raise self._fail("ADAPTION_RESPONSE_ERROR", "Response output_text was empty.", experiment=experiment)
        cleaned = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", text, flags=re.I)
        try:
            parsed = json.loads(cleaned)
        except json.JSONDecodeError:
            raise self._fail("ADAPTION_PARSE_ERROR", "Response output_text was not valid JSON.", "JSONDecodeError", experiment) from None
        self.last_metadata["json_parsing_succeeded"] = True
        return parsed


class KeywordLeakHunter:
    """Deterministic local fallback; replace with ModelInferenceBackend for Adaption."""

    _RULES = {
        "TARGET_LEAKAGE": re.compile(r"(target|outcome|label).{0,80}(included|used|input|feature)|feature.{0,80}(derived from|after|only recorded after).{0,40}(target|outcome|event)", re.I | re.S),
        "PREPROCESSING_LEAKAGE": re.compile(r"(fit|fitted|calculate|calculated|learn).{0,60}(scal|standardiz|normaliz|imput|transform).{0,80}(full|entire|complete|all) (data|dataset|feature|matrix)|(scal|standardiz|normaliz|imput|transform).{0,60}(fit|fitted|learn).{0,60}(full|entire|complete|all) (data|dataset|feature|matrix)|before.{0,40}(split|partition).{0,50}(scal|imput|mean|variance)", re.I | re.S),
        "TEMPORAL_LEAKAGE": re.compile(r"(future|next.day|t\s*\+\s*1|after the (target|event)|only observed in (april|the future)).{0,80}(feature|predict|outcome|record)|feature.{0,60}(future|next.day|after the event)", re.I | re.S),
        "DUPLICATE_CONTAMINATION": re.compile(r"(duplicate|exact cop(?:y|ies)|near.identical|matching) (records|rows|observations|copies).{0,100}(train|test|partition|split)|(train|test).{0,80}(duplicate|same original observation)", re.I | re.S),
        "INVALID_SPLIT": re.compile(r"(randomly shuffled|random split|randomly split).{0,100}(time.series|temporal|patient|subject|device|group|future|earlier)|(rows|observations|records).{0,100}(same patient|same device|same subject).{0,50}(both|train|test)|(patient|device|subject).{0,80}(both training and test|both train and test)", re.I | re.S),
    }

    def infer(self, experiment: str) -> dict[str, Any]:
        issues = [label for label, rule in self._RULES.items() if rule.search(experiment)]
        return validate_result({"issues": issues, "metric_checks": []})