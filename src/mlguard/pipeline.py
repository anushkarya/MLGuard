"""LeakHunter → MetricMedic → result aggregation → canonical JSON validation."""
from __future__ import annotations

import re
from typing import Any, Mapping

from .leak_hunter import AdaptionInferenceBackend, AdaptionInferenceError, InferenceBackend, KeywordLeakHunter
from .metric_medic import ConfusionMatrix, MetricMedic
from .schema import SchemaError, validate_json, validate_result


class InvalidModelOutputError(ValueError):
    """Inference returned data outside the canonical MLGuard schema."""


def extract_confusion_matrix(text: str) -> ConfusionMatrix | None:
    values: dict[str, int] = {}
    for key in ("TP", "FP", "FN", "TN"):
        found = re.findall(rf"\b{key}\s*[=:]\s*(\d+)\b", text, re.I)
        if len(found) > 1:
            return None
        if found:
            values[key.lower()] = int(found[0])
    return ConfusionMatrix(**values) if len(values) == 4 else None


def extract_reported_metrics(text: str) -> dict[str, float]:
    aliases = {"accuracy": r"accuracy", "precision": r"precision", "recall": r"recall", "f1": r"f1(?:[-_ ]?score)?"}
    reported: dict[str, float] = {}
    for field, alias in aliases.items():
        matches = re.findall(rf"\b{alias}\s*[:=]\s*(\d+(?:\.\d+)?)\s*(%)?", text, re.I)
        if len(matches) == 1:
            value, percent = matches[0]
            number = float(value)
            reported[field] = number / 100 if percent else number
    return reported


class MLGuardPipeline:
    def __init__(self, inference: InferenceBackend | None = None, metric_medic: MetricMedic | None = None) -> None:
        self.inference = inference or KeywordLeakHunter()
        self.metric_medic = metric_medic or MetricMedic()

    def analyze(self, experiment: str) -> dict[str, Any]:
        if not isinstance(experiment, str) or not experiment.strip():
            raise ValueError("experiment description must be a non-empty string")
        try:
            model_output = self.inference.infer(experiment)
            model_result = validate_json(model_output) if isinstance(model_output, str) else validate_result(dict(model_output))
        except AdaptionInferenceError:
            raise
        except (SchemaError, TypeError, ValueError) as exc:
            if not isinstance(self.inference, AdaptionInferenceBackend):
                raise InvalidModelOutputError(str(exc)) from exc
            diagnostics = getattr(self.inference, "last_metadata", {})
            diagnostics.update({"error_category": "ADAPTION_SCHEMA_ERROR", "provider_error_type": type(exc).__name__,
                                "provider_error_message": "Response JSON did not satisfy the canonical MLGuard schema.",
                                "schema_validation_succeeded": False})
            raise AdaptionInferenceError("ADAPTION_SCHEMA_ERROR", "Adaption output did not match the MLGuard schema.", dict(diagnostics)) from None
        else:
            diagnostics = getattr(self.inference, "last_metadata", None)
            if isinstance(diagnostics, dict):
                diagnostics["schema_validation_succeeded"] = True

        checks: list[dict[str, float | str]] = []
        matrix = extract_confusion_matrix(experiment)
        reported = extract_reported_metrics(experiment)
        if matrix is not None and reported:
            checks = self.metric_medic.compare(matrix, reported)
        return validate_result({"issues": model_result["issues"], "metric_checks": checks})


def analyze_experiment(experiment: str, inference: InferenceBackend | None = None) -> dict[str, Any]:
    return MLGuardPipeline(inference=inference).analyze(experiment)