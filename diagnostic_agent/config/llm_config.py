"""Environment-based configuration for MaintAI's OpenAI-compatible API."""

import os
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI


PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Resolve .env independently of the caller's working directory. The project's
# current .env values take precedence over stale process-level configuration.
# Environment variables still work when no .env file is present.
load_dotenv(PROJECT_ROOT / ".env", override=True)


def _required_variable(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise ValueError(
            f"Missing required configuration variable: {name}. "
            "Set it in the environment or the project .env file."
        )
    return value


def get_llm_client() -> OpenAI:
    """Create a client using local credentials and SDK timeout/retry defaults."""
    return OpenAI(
        api_key=_required_variable("LEHMUS_API_KEY"),
        base_url=_required_variable("LEHMUS_BASE_URL"),
    )


def get_model_id() -> str:
    """Return the configured model ID without supplying a stale fallback."""
    return _required_variable("LEHMUS_MODEL")
