"""Validation for the canonical MLGuard completion schema."""
from __future__ import annotations

import json
import math
from typing import Any

ISSUE_LABELS = frozenset({"TARGET_LEAKAGE", "PREPROCESSING_LEAKAGE", "TEMPORAL_LEAKAGE", "DUPLICATE_CONTAMINATION", "INVALID_SPLIT"})
METRIC_FIELDS = frozenset({"accuracy", "precision", "recall", "f1"})


class SchemaError(ValueError):
    pass


def validate_result(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != {"issues", "metric_checks"}:
        raise SchemaError("result must contain exactly issues and metric_checks")
    issues, checks = value["issues"], value["metric_checks"]
    if not isinstance(issues, list) or any(not isinstance(x, str) or x not in ISSUE_LABELS for x in issues):
        raise SchemaError("issues must be an array of canonical issue labels")
    if len(issues) != len(set(issues)):
        raise SchemaError("issues must not contain duplicates")
    if not isinstance(checks, list):
        raise SchemaError("metric_checks must be an array")
    for index, check in enumerate(checks):
        if not isinstance(check, dict) or set(check) != {"field", "reported", "correct"}:
            raise SchemaError(f"metric_checks[{index}] must contain field, reported, and correct")
        if check["field"] not in METRIC_FIELDS:
            raise SchemaError(f"metric_checks[{index}].field is not canonical")
        for key in ("reported", "correct"):
            number = check[key]
            if isinstance(number, bool) or not isinstance(number, (float, int)) or not math.isfinite(number):
                raise SchemaError(f"metric_checks[{index}].{key} must be finite numeric data")
            if not 0 <= number <= 1:
                raise SchemaError(f"metric_checks[{index}].{key} must be between 0 and 1")
    return value


def validate_json(text: str) -> dict[str, Any]:
    try:
        parsed = json.loads(text)
    except (TypeError, json.JSONDecodeError) as exc:
        raise SchemaError(f"invalid JSON: {exc}") from exc
    return validate_result(parsed)