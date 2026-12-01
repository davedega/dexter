"""Load local configuration without overriding deployment environment values."""

import os
from pathlib import Path

from dotenv import load_dotenv


class ConfigurationError(RuntimeError):
    """A safe public startup configuration error."""


def load_environment() -> None:
    try:
        load_dotenv(Path.cwd() / ".env", override=False, interpolate=False)
    except (OSError, ValueError):
        raise ConfigurationError("Could not load local .env configuration.") from None
    default = os.getenv("DEXTER_LLM_DEFAULT_PROVIDER", "").strip()
    if default and "DEXTER_LLM_PROVIDERS" not in os.environ:
        os.environ["DEXTER_LLM_PROVIDERS"] = os.getenv("LLM_PROVIDER") or default