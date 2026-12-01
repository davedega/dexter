"""Run the Dega Dexter host."""

import uvicorn

from .config import ConfigurationError, load_environment
from .llm import LLMConfigurationError
from .logging_config import configure_logging
from .runtime import build_app


def main() -> None:
    try:
        load_environment()
        configure_logging()
        app = build_app()
    except (ConfigurationError, LLMConfigurationError) as error:
        raise SystemExit(f"Configuration error: {error}") from None
    uvicorn.run(
        app,
        host="127.0.0.1",
        port=8000,
        log_level="info",
    )


if __name__ == "__main__":
    main()
