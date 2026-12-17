"""Structural checks for MLGuard prompt/completion datasets."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

ISSUE_LABELS = {
    "TARGET_LEAKAGE", "PREPROCESSING_LEAKAGE", "TEMPORAL_LEAKAGE",
    "DUPLICATE_CONTAMINATION", "INVALID_SPLIT",
}
METRIC_FIELDS = {"accuracy", "precision", "recall", "f1"}


def validate_completion(raw: str) -> list[str]:
    findings: list[str] = []
    try:
        value = json.loads(raw)
    except (TypeError, json.JSONDecodeError) as exc:
        return [f"completion_json_invalid: {exc}"]
    if not isinstance(value, dict):
        return ["completion_json_invalid: completion is not a JSON object"]
    if set(value) != {"issues", "metric_checks"}:
        findings.append("completion_keys_invalid")
    issues = value.get("issues")
    if not isinstance(issues, list):
        findings.append("issues_not_array")
    else:
        for label in issues:
            if label not in ISSUE_LABELS:
                findings.append(f"unknown_issue_label:{label}")
    checks = value.get("metric_checks")
    if not isinstance(checks, list):
        findings.append("metric_checks_not_array")
    else:
        for index, check in enumerate(checks, start=1):
            if not isinstance(check, dict) or set(check) != {"field", "reported", "correct"}:
                findings.append(f"metric_check_{index}_shape_invalid")
                continue
            if check.get("field") not in METRIC_FIELDS:
                findings.append(f"metric_check_{index}_field_invalid")
            for key in ("reported", "correct"):
                number = check.get(key)
                if isinstance(number, bool) or not isinstance(number, (int, float)):
                    findings.append(f"metric_check_{index}_{key}_not_numeric")
                elif not 0 <= number <= 1:
                    findings.append(f"metric_check_{index}_{key}_outside_0_1")
    return findings


def audit_dataset(path: str | Path) -> tuple[list[dict[str, Any]], dict[str, int]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8-sig", newline="") as handle:
        for row_number, row in enumerate(csv.DictReader(handle), start=2):
            findings = validate_completion(row.get("completion", ""))
            rows.append({"row": row_number, "findings": findings, **row})
    summary = {
        "total_rows": len(rows),
        "pass_rows": sum(not row["findings"] for row in rows),
        "fail_rows": sum(bool(row["findings"]) for row in rows),
    }
    return rows, summary


def audit_pilot(path: str | Path) -> dict[str, Any]:
    total = passed = 0
    errors: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            total += 1
            try:
                row = json.loads(line)
                findings = validate_completion(row.get("completion", "")) if isinstance(row, dict) else ["row_not_object"]
            except json.JSONDecodeError as exc:
                findings = [f"row_json_invalid:{exc}"]
            if findings:
                errors.append({"line": line_number, "findings": findings})
            else:
                passed += 1
    return {"status": "PASS" if not errors else "FAIL", "total_rows": total, "pass_rows": passed, "errors": errors}
