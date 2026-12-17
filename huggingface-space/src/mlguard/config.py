"""Project-local configuration loading and safe presence-only diagnostics."""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ENV_FILE = PROJECT_ROOT / ".env"

# Explicit path makes configuration independent of the caller's working directory.
load_dotenv(dotenv_path=ENV_FILE, override=True)


def configuration_status() -> dict[str, bool]:
    """Return only presence flags; never return or log environment values."""
    return {
        "api_key_present": bool(os.environ.get("ADAPTION_API_KEY")),
        "model_present": bool(os.environ.get("ADAPTION_MODEL")),
    }


class InferenceConfigurationError(RuntimeError):
    pass


def resolve_inference_mode() -> str:
    """Resolve only the two real modes; missing auto configuration is unavailable."""
    requested = os.getenv("MLGUARD_INFERENCE", "auto").strip().lower()
    if requested in {"rule_based", "rules"}:
        return "rule_based"
    if requested not in {"", "auto", "adaption"}:
        raise InferenceConfigurationError("MLGUARD_INFERENCE must be auto, adaption, or rule_based")
    present = configuration_status()
    if not present["api_key_present"]:
        raise InferenceConfigurationError("ADAPTION_API_KEY is missing; select rule_based explicitly or configure Adaption")
    if not present["model_present"]:
        raise InferenceConfigurationError("ADAPTION_MODEL is missing; select rule_based explicitly or configure Adaption")
    return "adaption"
