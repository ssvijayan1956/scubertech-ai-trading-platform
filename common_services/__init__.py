"""Common Services shared by all Scubertech AI Platform agents and APIs."""

from common_services.config import (
    DEEPSEEK_MODEL,
    GROQ_MODEL,
    get_chat_model,
    resolve_active_provider,
    resolve_secret,
)

__all__ = [
    "DEEPSEEK_MODEL",
    "GROQ_MODEL",
    "get_chat_model",
    "resolve_active_provider",
    "resolve_secret",
]
