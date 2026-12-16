"""
Unified configuration, secret resolution, and LLM factory for Scubertech AI Platform.

Resolves secrets in priority order:
  1. Explicit UI / API override
  2. Streamlit Cloud `st.secrets`
  3. `.env` / OS environment variables
"""

import os
from typing import Literal

from dotenv import load_dotenv
from langchain_deepseek import ChatDeepSeek
from langchain_groq import ChatGroq

_BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
load_dotenv(os.path.join(_BASE_DIR, ".env"), override=True)

GROQ_MODEL = "openai/gpt-oss-120b"
DEEPSEEK_MODEL = "deepseek-chat"


def resolve_secret(name: str, override: str | None = None) -> str:
    if override and override.strip():
        return override.strip()
    try:
        import streamlit as st

        if name in st.secrets:
            val = str(st.secrets[name]).strip()
            if val:
                return val
    except Exception:
        pass
    return os.getenv(name, "").strip()


def resolve_active_provider(
    provider: Literal["auto", "groq", "deepseek"] = "auto",
    groq_api_key: str | None = None,
    deepseek_api_key: str | None = None,
) -> tuple[Literal["groq", "deepseek"], str, str]:
    g_key = resolve_secret("GROQ_API_KEY", groq_api_key)
    d_key = resolve_secret("DEEPSEEK_API_KEY", deepseek_api_key)

    if provider == "groq":
        if not g_key:
            raise ValueError("Groq selected, but GROQ_API_KEY is missing.")
        return "groq", GROQ_MODEL, g_key

    if provider == "deepseek":
        if not d_key:
            raise ValueError("DeepSeek selected, but DEEPSEEK_API_KEY is missing.")
        return "deepseek", DEEPSEEK_MODEL, d_key

    if g_key:
        return "groq", GROQ_MODEL, g_key
    if d_key:
        return "deepseek", DEEPSEEK_MODEL, d_key

    raise ValueError(
        "No LLM API key found. Add GROQ_API_KEY or DEEPSEEK_API_KEY to Secrets, .env, or sidebar."
    )


def get_chat_model(
    provider: Literal["auto", "groq", "deepseek"] = "auto",
    groq_api_key: str | None = None,
    deepseek_api_key: str | None = None,
    temperature: float = 0.0,
    max_tokens: int = 900,
    reasoning_effort: str = "low",
):
    chosen, model_name, key = resolve_active_provider(
        provider=provider,
        groq_api_key=groq_api_key,
        deepseek_api_key=deepseek_api_key,
    )
    if chosen == "groq":
        return (
            ChatGroq(
                model=model_name,
                api_key=key,
                temperature=temperature,
                max_tokens=max_tokens + 700,
                reasoning_effort=reasoning_effort,
                max_retries=6,
            ),
            chosen,
            model_name,
        )
    return (
        ChatDeepSeek(
            model=model_name,
            api_key=key,
            temperature=temperature,
            max_tokens=max_tokens,
            max_retries=4,
        ),
        chosen,
        model_name,
    )
