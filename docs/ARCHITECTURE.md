# Architecture

## Components

- **Browser:** `web/index.html`, `web/app.js`, and `web/styles.css` provide the experiment form, progress state, issue/metric report, and copyable canonical JSON.
- **Gradio web/API server:** `src/mlguard/gradio_server.py` uses Gradio Server Mode (FastAPI-based) to serve the existing static application and named status, demo, and audit API callbacks. `scripts/run_web.py` and the Hugging Face `app.py` entrypoint use this server. `src/mlguard/server.py` remains a standard-library HTTP adapter for local compatibility and tests; both web adapters call the same `audit_service.py` for authentication, rate limits, auditing, schema checks, and safe errors.
- **Configuration:** `src/mlguard/config.py` loads `.env` from the resolved project root before adapter configuration is read. Startup logs only Adaption credential-presence booleans. Health and status responses do not include API-key values or the separate reviewer access token.
- **LeakHunter inference:** `src/mlguard/leak_hunter.py` defines the inference contract, Adaption Responses API adapter, and explicitly selectable local keyword backend.
- **Pipeline and schema:** `src/mlguard/pipeline.py` coordinates inference, schema validation, deterministic metric checking, and final aggregation. `src/mlguard/schema.py` enforces the canonical result shape.
- **MetricMedic:** `src/mlguard/metric_medic.py` contains the deterministic binary metric formulas.

## Request flow

1. The browser calls Gradio's `/audit` API through the pinned `@gradio/client` library, passing the experiment description and reviewer token as inputs. This client forwards Hugging Face's ZeroGPU iframe authentication headers. The token field is password-masked and cleared after submission; the service compares it with `MLGUARD_ACCESS_TOKEN` server-side and never logs or returns it. API endpoint visibility is not used as an access control.
2. The server resolves `MLGUARD_INFERENCE`. In the default `auto` mode, present Adaption key and model configuration selects hosted inference. `rule_based` must be explicitly selected; an Adaption error does not trigger a fallback.
3. The Adaption adapter sends the description and concise JSON-only instructions to the configured model through `client.responses.with_raw_response.create`. The current request sets `max_output_tokens=1200`, temperature to zero, stores no provider response, and disables SDK retries.
4. The adapter rejects non-completed responses (including incomplete responses) before output extraction and parsing. Completed output text is parsed as JSON. Provider errors, malformed JSON, and invalid output are returned as sanitized errors rather than partial findings.
5. `MLGuardPipeline` validates the model result against the canonical schema. Model-supplied metric-check values are not used as the final calculations.
6. The pipeline looks for one explicit TP, FP, FN, and TN count and parses explicitly reported metrics from the description. Only when both a complete matrix and reported metric values exist does MetricMedic compare them and emit incorrect checks.
7. The final object is validated again and returned. The browser renders the findings and the `issues`/`metric_checks` JSON.

Unauthenticated users can request the fixed Gradio `/demo` callback (the local compatibility server also keeps `/api/demo`). It validates and returns a precomputed target-leakage result without constructing an inference pipeline. Live audit requests are protected by a process-local sliding-window limiter (3 requests per client address per 10 minutes and 10 total per process per hour by default). These budgets reset on restart and do not coordinate multiple replicas.

## Hosted and deterministic work

The hosted LLM is used only for LeakHunter's interpretation of experiment methodology in Adaption mode. It is not used for MetricMedic calculations. MetricMedic's formulas, zero-denominator behavior, reported-value parsing, comparison tolerance, and final schema checks run in local Python code. When explicitly selected, the local keyword LeakHunter is also deterministic, but it is a separate demonstration mode and is less capable than the hosted model.

The current schema allows exactly `issues` and `metric_checks`. Issue labels are restricted to `TARGET_LEAKAGE`, `PREPROCESSING_LEAKAGE`, `TEMPORAL_LEAKAGE`, `DUPLICATE_CONTAMINATION`, and `INVALID_SPLIT`. Metric fields are restricted to accuracy, precision, recall, and F1; values must be finite numbers from 0 to 1.