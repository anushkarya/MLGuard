# Together endpoint setup

This integration is an OpenAI-compatible inference client for a separately deployed Together endpoint. It does not train, upload, merge, or deploy the LoRA adapter.

## What must be verified before enabling Together mode

1. The supplied project files include `model/adapter_config.json`, but **do not include trained weights** such as `adapter_model.safetensors` or `adapter_model.bin`. Configuration metadata alone cannot be loaded as a PEFT adapter.
2. The adapter metadata names `togethercomputer/Qwen3.5-2B` as `base_model_name_or_path`. That exact identifier has not been verified against an authoritative model repository. Do not silently replace it with a different Qwen model. Confirm the model used for training from the training run and checkpoint metadata first.
3. Confirm that the actual base model, adapter rank/target modules, tokenizer, chat template, and checkpoint format are supported by the chosen Together deployment path. Together documentation describes custom open-weight deployment from Hugging Face or S3, but that alone does not prove compatibility of this specific adapter/base-model pair.
4. Deploy the exact verified base model plus trained adapter and retain the provider-issued endpoint identifier.
5. Configure the Hugging Face Space secrets/variables:
   - Secret: `TOGETHER_API_KEY`
   - Variable: `MLGUARD_MODEL` set to the endpoint identifier, not the adapter repository name
   - Variable: `MLGUARD_INFERENCE=together`
6. Test a live request from the Space and inspect the sanitized inference metadata. Mocked tests are not proof that a provider endpoint exists or that the adapter is being served.

## Existing app behaviour

The backend fails closed if Together inference fails; it does not silently switch to Adaption or keyword rules. MetricMedic remains deterministic: model-supplied `metric_checks` are discarded and recalculated only when the experiment description supplies an explicit confusion matrix and explicitly reported metrics.

Keep `MLGUARD_ACCESS_TOKEN` separate from `TOGETHER_API_KEY`. Store credentials in the deployment platform's secret manager, never in source control.
