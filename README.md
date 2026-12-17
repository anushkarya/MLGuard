# MLGuard

MLGuard is an experiment-integrity auditing application for reviewing machine-learning experiment methodology and validating explicitly reported binary-classification metrics. It combines a model-assisted leakage review with a deterministic metric-checking stage.

## What it checks

The canonical issue labels are:

- `TARGET_LEAKAGE`
- `PREPROCESSING_LEAKAGE`
- `TEMPORAL_LEAKAGE`
- `DUPLICATE_CONTAMINATION`
- `INVALID_SPLIT`

MetricMedic only calculates metrics when the experiment description contains an explicit confusion matrix (TP, FP, FN, TN). It compares those deterministic values with metrics explicitly reported in the description. It does not invent counts or fill in missing metrics.

## Project structure

- `src/mlguard/` — inference adapters, audit service, validation pipeline, MetricMedic, and HTTP/Gradio servers
- `web/` — existing browser interface
- `tests/` — security, API, Gradio, schema, and inference integration tests
- `scripts/` — local launch and dataset-validation utilities
- `docs/` — architecture, dataset, evaluation, model-card, and provider setup notes
- `model/` — supplied adapter configuration metadata
- `huggingface-space/` — self-contained Hugging Face Space deployment copy

## Run locally

Python 3.11 or newer is recommended.

```bash
python -m venv .venv
# Windows PowerShell:
.venv\\Scripts\\Activate.ps1
# macOS/Linux:
source .venv/bin/activate

python -m pip install -r requirements-dev.txt
cp .env.example .env
python scripts/run_web.py
```

Then open the local URL printed by the server.

## Inference configuration

Select the provider explicitly using environment variables:

| Mode | Required variables | Behaviour |
| --- | --- | --- |
| `auto` | `ADAPTION_API_KEY`, `ADAPTION_MODEL` | Selects the existing Adaption backend when both values are present. |
| `adaption` | `ADAPTION_API_KEY`, `ADAPTION_MODEL` | Uses Adaption Responses API. |
| `together` | `TOGETHER_API_KEY`, `MLGUARD_MODEL` | Calls the explicitly configured Together-compatible deployed endpoint. |
| `rule_based` | none | Selects the deterministic keyword demonstration backend. |

The application does not silently fall back to another backend after a provider request fails. `MLGUARD_MODEL` is the deployed endpoint identifier issued by Together; it is not the Hugging Face adapter repository name.

For hosted reviewer access, set `MLGUARD_REQUIRE_AUTH=true` and `MLGUARD_ACCESS_TOKEN` to a long random reviewer token. Keep this separate from the provider API key. Configure secrets in the deployment platform's secret manager; never commit `.env` or paste secrets into issue trackers.

## Model and adapter status

The supplied `model/adapter_config.json` identifies a LoRA adapter with base-model metadata `togethercomputer/Qwen3.5-2B`. The project upload did **not** include an adapter weight file such as `adapter_model.safetensors`. Configuration metadata alone is not a usable adapter.

The current Together integration is an inference client for a deployed endpoint. It does not upload, merge, train, or deploy the adapter. Before enabling Together mode, the actual trained weights, exact base-model compatibility, tokenizer/chat template, and provider deployment must be verified. No live adapter inference is claimed by this repository snapshot.

## Tests

Run the automated software tests with:

```bash
python -m pytest -q
```

Passing software tests verify application behaviour; they are not a substitute for a held-out model evaluation. See `docs/EVALUATION.md` for the current evidence and limitations.
