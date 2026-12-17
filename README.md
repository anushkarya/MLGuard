# MLGuard

MLGuard is an experiment-integrity auditing application for identifying potential data leakage and validating explicitly reported classification metrics.

## Repository status

This is the initial source snapshot. See `docs/` for architecture, dataset, evaluation, and model-card notes. The Hugging Face Space deployment copy is in `huggingface-space/`.

## Important model note

The `model/` directory contains adapter configuration metadata only. The trained LoRA weights (`adapter_model.safetensors` or equivalent) are not included, so this repository does not yet contain a loadable trained adapter. The base-model identifier in that metadata must be verified before attempting deployment. No adapter inference is claimed by this snapshot.

## Run locally

Install dependencies from `requirements.txt` and follow the setup instructions in `README.md` and `docs/`. Do not commit `.env` files or API credentials. Configure secrets in the deployment platform's secret manager.
