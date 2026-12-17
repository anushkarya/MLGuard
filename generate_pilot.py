from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

ISSUES = [
    "TARGET_LEAKAGE",
    "PREPROCESSING_LEAKAGE",
    "TEMPORAL_LEAKAGE",
    "DUPLICATE_CONTAMINATION",
    "INVALID_SPLIT",
]

def fmt(x: float) -> float:
    return round(float(x), 3)

def output(issues=None, metric_checks=None):
    return {
        "issues": sorted(issues or []),
        "metric_checks": metric_checks or []
    }

def make_pipeline_case(rng, issue, i):
    feature = rng.choice(["risk_score", "lab_result", "customer_status", "claim_flag", "outcome_code"])
    dataset = rng.choice(["patient records", "transaction records", "sensor readings", "customer observations"])
    model = rng.choice(["Random Forest", "logistic regression", "gradient boosting", "a neural network"])
    split = rng.choice(["training and test sets", "development and holdout partitions", "training and evaluation subsets"])

    if issue == "TARGET_LEAKAGE":
        descriptions = [
            f"A {model} predicts the final outcome for {dataset}. The feature table includes {feature}, which is calculated from the final outcome after it occurs.",
            f"To predict the target for {dataset}, the researcher includes {feature}. This field is populated only after the target event has been recorded.",
            f"The prediction pipeline uses {feature}, a variable derived from the outcome being predicted, as an input to the {model}."
        ]
        text = rng.choice(descriptions)
        return text, output([issue]), "target"

    if issue == "PREPROCESSING_LEAKAGE":
        descriptions = [
            f"The researcher fits a standardisation transform using all {dataset}, then divides the transformed data into {split}.",
            f"Before creating {split}, the mean and variance are calculated from the complete dataset and used to scale every observation.",
            f"The imputer and scaler are fitted on the full feature matrix. Only afterwards are {dataset} separated into {split}."
        ]
        text = rng.choice(descriptions)
        return text, output([issue]), "preprocess"

    if issue == "TEMPORAL_LEAKAGE":
        descriptions = [
            f"A model predicts demand at time t but uses a feature containing measurements recorded at time t+1.",
            f"The forecasting pipeline uses next-day information to predict the previous day's outcome for {dataset}.",
            f"To estimate an event at the end of March, the model receives a variable that is only observed in April."
        ]
        text = rng.choice(descriptions)
        return text, output([issue]), "temporal"

    if issue == "DUPLICATE_CONTAMINATION":
        descriptions = [
            f"Exact copies of some {dataset} are present in both the training and test partitions.",
            f"Near-identical records derived from the same original observation are randomly assigned to both {split}.",
            f"The dataset is randomly divided, but duplicate rows are not grouped before splitting and matching records occur on both sides."
        ]
        text = rng.choice(descriptions)
        return text, output([issue]), "duplicates"

    if issue == "INVALID_SPLIT":
        descriptions = [
            f"Each patient has multiple records, but individual rows are randomly split into {split}; records from the same patient can occur in both.",
            f"A time-series forecasting dataset is randomly shuffled before splitting, so future observations can enter the training partition while earlier observations enter the test partition.",
            f"Repeated measurements from the same device are split independently, although the evaluation is intended to measure performance on unseen devices."
        ]
        text = rng.choice(descriptions)
        return text, output([issue]), "split"

    raise ValueError(issue)

def make_valid_case(rng, i):
    descriptions = [
        "The data is divided into training and test partitions first. The scaler is fitted only on the training features and then applied unchanged to the test features.",
        "A forecasting model is evaluated with a chronological split. All predictor values are available at the time each prediction is made.",
        "Records are grouped by patient before splitting, so no patient appears in both training and test partitions.",
        "The target is excluded from the feature matrix, and preprocessing parameters are learned only from the training partition."
    ]
    return rng.choice(descriptions), output(), "valid"

def metric_values(tp, fp, fn, tn):
    total = tp + fp + fn + tn
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    accuracy = (tp + tn) / total if total else 0.0
    return {
        "accuracy": fmt(accuracy),
        "precision": fmt(precision),
        "recall": fmt(recall),
        "f1": fmt(f1)
    }

def make_metric_case(rng, i):
    # Positive denominators are guaranteed by these ranges.
    tp = rng.randint(35, 90)
    fp = rng.randint(5, 25)
    fn = rng.randint(5, 25)
    tn = rng.randint(35, 90)
    correct = metric_values(tp, fp, fn, tn)
    field = rng.choice(list(correct))
    reported = dict(correct)
    # Make a clearly incorrect but plausible value, different from the correct rounded value.
    delta = rng.choice([-0.12, -0.08, 0.08, 0.12])
    bad = min(0.99, max(0.01, correct[field] + delta))
    reported[field] = fmt(bad)

    text = (
        f"A binary classifier was evaluated with this confusion matrix: "
        f"TP={tp}, FP={fp}, FN={fn}, TN={tn}. "
        f"The report gives accuracy={reported['accuracy']}, "
        f"precision={reported['precision']}, recall={reported['recall']}, "
        f"and F1={reported['f1']}. Check the reported values."
    )
    expected = output([], [{
        "field": field,
        "reported": reported[field],
        "correct": correct[field]
    }])
    return text, expected, "metric_" + field

def build_pilot(seed=20261216):
    rng = random.Random(seed)
    rows = []
    # 5 examples per pipeline class + 5 valid + 15 metric checks = 45 pilot cases.
    for issue in ISSUES:
        for i in range(5):
            text, expected, family = make_pipeline_case(rng, issue, i)
            rows.append((text, expected, issue, family))
    for i in range(5):
        text, expected, family = make_valid_case(rng, i)
        rows.append((text, expected, "NO_ISSUE", family))
    for i in range(15):
        text, expected, family = make_metric_case(rng, i)
        rows.append((text, expected, "METRIC_INCONSISTENCY", family))

    rng.shuffle(rows)
    result = []
    for idx, (text, expected, scenario_type, family) in enumerate(rows, start=1):
        prompt = (
            "You are an ML experiment integrity auditor. Identify supported "
            "methodological issues and reported metric inconsistencies. "
            "Use only these issue labels: " + ", ".join(ISSUES) + ". "
            "For each incorrect reported metric, provide its field, reported "
            "value and correct value. If no issue is present, use empty arrays. "
            "Return valid JSON only with keys issues and metric_checks.\n\n"
            "Experiment:\n" + text
        )
        result.append({
            "prompt": prompt,
            "completion": json.dumps(expected, separators=(",", ":"), sort_keys=True),
            "metadata": {
                "id": f"PILOT-{idx:03d}",
                "scenario_type": scenario_type,
                "template_family": family,
                "split": "pilot"
            }
        })
    return result

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="data/pilot.jsonl")
    parser.add_argument("--seed", type=int, default=20261216)
    args = parser.parse_args()

    rows = build_pilot(args.seed)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    with out.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"Wrote {len(rows)} pilot examples to {out}")
    print("Counts:")
    counts = {}
    for row in rows:
        label = row["metadata"]["scenario_type"]
        counts[label] = counts.get(label, 0) + 1
    for label, count in sorted(counts.items()):
        print(f"  {label}: {count}")

if __name__ == "__main__":
    main()