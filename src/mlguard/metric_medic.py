"""Deterministic binary classification metric calculations."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping


@dataclass(frozen=True)
class ConfusionMatrix:
    tp: int
    fp: int
    fn: int
    tn: int

    def __post_init__(self) -> None:
        for name in ("tp", "fp", "fn", "tn"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")


class MetricMedic:
    """Calculate metrics and return only reported metrics that exceed tolerance.

    Absolute tolerance defaults to 0.005, suitable for two-decimal reporting.
    Zero denominators yield 0.0; missing reported metrics are omitted.
    """

    def __init__(self, tolerance: float = 0.005) -> None:
        if isinstance(tolerance, bool) or not isinstance(tolerance, (float, int)) or not math.isfinite(tolerance) or tolerance < 0:
            raise ValueError("tolerance must be a finite non-negative number")
        self.tolerance = float(tolerance)

    @staticmethod
    def calculate(matrix: ConfusionMatrix) -> dict[str, float]:
        tp, fp, fn, tn = matrix.tp, matrix.fp, matrix.fn, matrix.tn
        total = tp + fp + fn + tn
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        return {
            "accuracy": (tp + tn) / total if total else 0.0,
            "precision": precision,
            "recall": recall,
            "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        }

    def compare(self, matrix: ConfusionMatrix, reported: Mapping[str, float]) -> list[dict[str, float | str]]:
        calculated = self.calculate(matrix)
        incorrect: list[dict[str, float | str]] = []
        for field, value in reported.items():
            normalized = field.lower().replace("_", "-").replace("-score", "")
            if normalized not in calculated or isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value):
                continue
            if not math.isclose(float(value), calculated[normalized], rel_tol=0.0, abs_tol=self.tolerance):
                incorrect.append({"field": normalized, "reported": float(value), "correct": calculated[normalized]})
        return incorrect