# MLGuard trained-adapter inference setup

This patch adds an optional Together-compatible hosted inference mode.
It does not deploy the adapter. Before enabling it, create a supported
Together endpoint that serves the Qwen3.5-2B base model with the uploaded
PEFT adapter attached, and confirm the endpoint's chat-completions API.

Add these Hugging Face Space Secrets:
- `TOGETHER_API_KEY`: the Together API key
- `MLGUARD_MODEL`: the exact endpoint/model identifier issued by Together

Set this Hugging Face Space Variable:
- `MLGUARD_INFERENCE=together`

Keep the existing reviewer access secret `MLGUARD_ACCESS_TOKEN`.
Do not set `MLGUARD_MODEL` to the Hugging Face adapter repository name
unless Together explicitly tells you that this is the deployed endpoint ID.

MetricMedic remains deterministic: model-provided `metric_checks` are
deliberately discarded and recalculated by MLGuard from the confusion
matrix in the experiment description.