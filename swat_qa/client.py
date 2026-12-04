from __future__ import annotations

import os
from typing import Dict, Optional

try:  # optional: only needed for vendor (OpenAI-compatible) endpoints
    from openai import OpenAI
except ImportError:  # pragma: no cover
    OpenAI = None  # type: ignore[assignment,misc]


DEFAULT_MODEL_BY_PROVIDER: Dict[str, str] = {
    "deepseek": "deepseek-v4-flash",
    "glm": "glm-5",
    "minimax": "MiniMax-M2.7",
    "openai": "gpt-4o-mini",
}


def resolve_default_model(provider: str, model: Optional[str]) -> str:
    if model:
        return model
    return DEFAULT_MODEL_BY_PROVIDER.get(provider.lower(), DEFAULT_MODEL_BY_PROVIDER["openai"])


def build_chat_completion_extra_body(provider: str, deepseek_thinking: str = "disabled") -> Optional[Dict[str, Dict[str, str]]]:
    if provider.lower() != "deepseek":
        return None
    if deepseek_thinking not in {"disabled", "enabled"}:
        raise ValueError("deepseek_thinking must be 'disabled' or 'enabled'.")
    return {"thinking": {"type": deepseek_thinking}}


def create_chat_client(provider: str, api_key: Optional[str], base_url: Optional[str]) -> OpenAI:
    prov = provider.lower()
    if prov == "deepseek":
        key = api_key or os.environ.get("DEEPSEEK_API_KEY") or os.environ.get("OPENAI_API_KEY")
        url = base_url or os.environ.get("DEEPSEEK_BASE_URL") or os.environ.get("OPENAI_BASE_URL") or "https://api.deepseek.com"
        if not key:
            raise RuntimeError("DeepSeek API key is missing. Set DEEPSEEK_API_KEY/OPENAI_API_KEY or pass --api-key.")
        return OpenAI(api_key=key, base_url=url)

    if prov == "glm":
        key = api_key or os.environ.get("GLM_API_KEY") or os.environ.get("OPENAI_API_KEY")
        url = base_url or os.environ.get("GLM_BASE_URL") or os.environ.get("OPENAI_BASE_URL") or "https://open.bigmodel.cn/api/paas/v4"
        if not key:
            raise RuntimeError("GLM API key is missing. Set GLM_API_KEY/OPENAI_API_KEY or pass --api-key.")
        return OpenAI(api_key=key, base_url=url)

    if prov == "minimax":
        key = api_key or os.environ.get("MINIMAX_API_KEY") or os.environ.get("OPENAI_API_KEY")
        url = base_url or os.environ.get("MINIMAX_BASE_URL") or os.environ.get("OPENAI_BASE_URL") or "https://api.minimaxi.com/v1"
        if not key:
            raise RuntimeError("Minimax API key is missing. Set MINIMAX_API_KEY/OPENAI_API_KEY or pass --api-key.")
        return OpenAI(api_key=key, base_url=url)

    key = api_key or os.environ.get("OPENAI_API_KEY")
    url = base_url or os.environ.get("OPENAI_BASE_URL")
    if not key:
        raise RuntimeError("OPENAI_API_KEY is missing. Set it or pass --api-key.")
    if url:
        return OpenAI(api_key=key, base_url=url)
    return OpenAI(api_key=key)
