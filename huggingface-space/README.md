---
title: MLGuard
sdk: gradio
sdk_version: 6.33.1
app_file: app.py
---
# MLGuard — Hugging Face Space

This folder is the self-contained Space deployment copy of MLGuard. The browser UI and Gradio callback contract are kept in `web/` and `src/mlguard/gradio_server.py`.

## Configure the Space

Set secrets in the Space Settings → Variables and secrets panel. Never commit credentials.

For an explicitly deployed Together endpoint:
- `MLGUARD_INFERENCE=together`
- `TOGETHER_API_KEY=<secret>`
- `MLGUARD_MODEL=<deployed endpoint identifier>`

`MLGUARD_MODEL` must be the endpoint identifier returned by the provider, not the Hugging Face adapter repository name. The service does not deploy or upload adapter weights itself.

Alternatively configure `ADAPTION_API_KEY` and `ADAPTION_MODEL` for the existing Adaption mode. `MLGUARD_INFERENCE=auto` selects Adaption only when its required variables are present; it does not fall back after inference errors. Use `rule_based` only when intentionally selecting the deterministic local demonstration backend.

For reviewer access, optionally set `MLGUARD_REQUIRE_AUTH=true` and `MLGUARD_ACCESS_TOKEN` to a separate long random token.

## Adapter caveat

The repository's `model/` directory contains adapter configuration metadata only. It does not contain trained LoRA weight files. The Space therefore cannot currently claim to load the adapter directly. Configure Together mode only after the exact adapter has actually been deployed to a supported endpoint and verified.

## Local run

Install `requirements.txt`, then start with `python app.py`. Use only secrets configured through environment variables.
