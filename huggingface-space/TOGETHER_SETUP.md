# Together endpoint setup

The Together backend in this project is an OpenAI-compatible inference client. It calls a deployed endpoint; it does not fine-tune, upload, merge, or deploy a PEFT adapter.

Before enabling it:
1. Verify the Hugging Face adapter repository includes the actual trained weight file (for example, `adapter_model.safetensors`) and inspect its `adapter_config.json`.
2. Confirm the adapter's exact `base_model_name_or_path`, model architecture, tokenizer, and chat template. Do not silently substitute another base model.
3. Deploy that exact base model plus adapter to a Together endpoint that explicitly supports the architecture and adapter format. Retain the provider-issued endpoint identifier.
4. Add `TOGETHER_API_KEY` as a Space Secret and `MLGUARD_MODEL` as the endpoint identifier. Set `MLGUARD_INFERENCE=together`.
5. Verify a live request from the Space and inspect sanitized inference metadata. A successful local mock test is not evidence of live endpoint availability.

The backend deliberately raises an error on failed provider calls. It never silently switches to Adaption or keyword rules. MetricMedic remains the deterministic authority for metrics derived from explicitly supplied TP/FP/FN/TN counts.

If the trained adapter weights or a verified compatible endpoint are unavailable, keep the current Adaption mode selected and describe it accurately; do not claim that adapter inference is running.
