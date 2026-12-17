# MLGuard Model Card

## System identity

- **System:** MLGuard experiment-integrity auditor
- **Hosted inference provider:** Adaption Labs
- **Hosted inference model used in the recorded smoke test:** `qwen3.5-397b`
- **Inference interface:** Adaption Responses API through the `adaption` Python SDK
- **Output cap:** 1,200 generated tokens per request
- **Training status:** No training or fine-tuning was performed for this project. The hosted model is used for inference only.

The application also contains an explicitly selectable local keyword-based LeakHunter. That mode is separate from the hosted model and was not the source of the successful live smoke-test result.

## Intended use

MLGuard is intended to help a reviewer inspect experiment descriptions for supported indicators of data leakage or an invalid evaluation split and to check reported binary metrics when the required counts are present. It is an assistive review tool. Findings should be checked against the actual data collection, feature construction, split logic, and evaluation code.

## Out-of-scope uses

MLGuard is not a clinical decision system, a medical diagnostic tool, or a substitute for domain review. It should not determine patient care, eligibility, access, deployment approval, or whether a model is safe. It does not certify an experiment or guarantee that a model's reported performance is valid.

## Inputs and outputs

The browser accepts an experiment description of up to 20,000 characters. In Adaption mode, the description is sent to the configured provider for inference. Avoid including API credentials, direct identifiers, or sensitive records in descriptions.

The canonical result has exactly two top-level keys:

```json
{
  "issues": [],
  "metric_checks": []
}
```

`issues` may contain any subset of `TARGET_LEAKAGE`, `PREPROCESSING_LEAKAGE`, `TEMPORAL_LEAKAGE`, `DUPLICATE_CONTAMINATION`, and `INVALID_SPLIT`, with no duplicate labels. Each metric check contains a canonical metric field, a reported value, and a calculated value. The backend parses and validates completed model JSON; incomplete responses are rejected before parsing and are not replaced with rule-based findings.

## Supported categories

- **TARGET_LEAKAGE:** A target, outcome, or outcome-derived field appears to be used as a predictor.
- **PREPROCESSING_LEAKAGE:** Preprocessing appears to use information outside the training partition.
- **TEMPORAL_LEAKAGE:** A feature may contain information unavailable at prediction time.
- **DUPLICATE_CONTAMINATION:** Duplicate or near-duplicate examples may cross evaluation partitions.
- **INVALID_SPLIT:** A split may violate temporal, group, or other independence requirements.

These labels describe the application taxonomy, not a claim that every category has been experimentally validated across varied real-world cases.

## Deterministic MetricMedic

MetricMedic is ordinary Python calculation, not LLM output. Given non-negative integer counts TP, FP, FN, and TN, it calculates accuracy `(TP + TN) / (TP + FP + FN + TN)`, precision `TP / (TP + FP)`, recall `TP / (TP + FN)`, and F1 as the harmonic mean of precision and recall. A zero denominator returns 0.0. Only explicitly reported metrics are compared; a check is returned only when the absolute difference exceeds 0.005. Without a complete confusion matrix, no metric value is invented.

## Evaluation status

The latest verified full local run completed with 57 tests covering metric calculations, schema behavior, HTTP/API behavior, authentication and rate limits, demo mode, dataset validation, and mocked Adaption success/failure cases. A single live browser smoke test using hosted `qwen3.5-397b` returned `TARGET_LEAKAGE`, an empty `metric_checks` array, and canonical JSON accepted by the schema validator. The description contained no confusion matrix, which explains the empty metric result.

This smoke test demonstrates a successful end-to-end example only. It is not a statistically meaningful model evaluation. The existing held-out test split contains 9 examples, and the repository does not report hosted-model scores on that split.

## Known limitations and risks

- Model findings can be incomplete, incorrect, or overly sensitive to wording; descriptions omit implementation details that may determine whether leakage exists.
- The UI shows a relevant excerpt as evidence, but the excerpt is not an independent proof of the issue.
- Metric extraction is text-based and only recognizes explicit counts and reported metric values in supported formats. It does not validate the provenance of those numbers.
- A single smoke test and a small test partition do not establish category-wise recall, precision, or generalization. The validation split has no positive issue labels; the test split has no positive `TARGET_LEAKAGE` or `DUPLICATE_CONTAMINATION` examples and no metric-check cases.
- Hosted inference transmits the experiment description to Adaption. Keep credentials and sensitive experiment data out of the description.
- The local rule-based mode is a separate lightweight implementation and should not be represented as hosted-model inference.
- No AutoScientist model training, fine-tuning, or model export has completed in the current challenge preparation. The training-only Adaption dataset expansion is still processing. The hosted model named above is inference-only and must not be described as a fine-tuned MLGuard model.

## Adapter artifact and deployment status (17 December 2026)

The project upload contains `model/adapter_config.json` but no trained PEFT checkpoint weights (such as `adapter_model.safetensors` or `adapter_model.bin`). The configuration names `togethercomputer/Qwen3.5-2B` as the base model, but that exact identifier has not been verified. It must be confirmed against the actual training run and checkpoint before deployment; do not substitute another base model without evidence.

The Together backend added to this repository is an API client for an already deployed endpoint. It does not load or deploy adapter files. No live adapter inference or Space deployment is claimed. The integration tests use a mock endpoint only.
