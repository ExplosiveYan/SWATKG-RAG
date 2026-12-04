"""Minimal OpenAI-style adapter for the corporate (locally deployed) LLM gateway.

Credentials are read from the environment only:
    GROUP_API_BASE_URL   e.g. https://host/aiadp
    GROUP_API_KEY
    GROUP_API_USERNAME
    GROUP_API_CHAT_PATH  optional, default /ai/v1/chat

Usage mirrors the subset of the OpenAI client used in this repo:
    client.chat.completions.create(model=..., messages=..., temperature=..., extra_body=...)
"""
from __future__ import annotations

import os
import time
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import requests

try:  # the gateway uses an internal certificate
    import urllib3

    urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
except Exception:  # pragma: no cover
    pass

# flags that switch reasoning off on the deployed DeepSeek / Qwen / GLM backends
NO_THINKING_FLAGS: Dict[str, Any] = {
    "thinking": {"type": "disabled"},
    "enable_thinking": False,
    "chat_template_kwargs": {"enable_thinking": False, "thinking": False},
}


class GroupAPIError(RuntimeError):
    pass


def _load_dotenv(path: str = ".env") -> None:
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


class _Completions:
    def __init__(self, owner: "GroupChatClient") -> None:
        self._owner = owner

    def create(self, model: str, messages: List[Dict[str, str]], temperature: float = 0.0,
               extra_body: Optional[Dict[str, Any]] = None, **kwargs: Any) -> Any:
        return self._owner._chat(model=model, messages=messages, temperature=temperature, extra_body=extra_body, **kwargs)


class GroupChatClient:
    def __init__(self, base_url: Optional[str] = None, api_key: Optional[str] = None, username: Optional[str] = None,
                 timeout: float = 300.0, max_retries: int = 5) -> None:
        _load_dotenv()
        self.base_url = (base_url or os.environ.get("GROUP_API_BASE_URL") or "").rstrip("/")
        self.api_key = api_key or os.environ.get("GROUP_API_KEY")
        self.username = username or os.environ.get("GROUP_API_USERNAME")
        self.chat_path = os.environ.get("GROUP_API_CHAT_PATH", "/ai/v1/chat")
        if not (self.base_url and self.api_key and self.username):
            raise GroupAPIError("Set GROUP_API_BASE_URL, GROUP_API_KEY and GROUP_API_USERNAME (env or .env).")
        self.timeout = timeout
        self.max_retries = max_retries
        self._session = requests.Session()
        self._session.headers.update({"X-API-Key": self.api_key, "X-Username": self.username})
        self.chat = SimpleNamespace(completions=_Completions(self))

    def _chat(self, model: str, messages: List[Dict[str, str]], temperature: float = 0.0,
              extra_body: Optional[Dict[str, Any]] = None, **kwargs: Any) -> Any:
        payload: Dict[str, Any] = {"model": model, "messages": messages, "temperature": temperature, "stream": False}
        payload.update(extra_body or {})
        payload.update({k: v for k, v in kwargs.items() if v is not None})
        last: Optional[Exception] = None
        for attempt in range(1, self.max_retries + 1):
            try:
                started = time.time()
                resp = self._session.post(self.base_url + self.chat_path, json=payload, timeout=self.timeout, verify=False)
                if resp.status_code != 200:
                    raise GroupAPIError(f"HTTP {resp.status_code}: {resp.text[:300]}")
                body = resp.json()
                data = body
                if isinstance(body, dict) and "choices" not in body and isinstance(body.get("data"), dict):
                    data = body["data"]
                if not isinstance(data, dict) or not data.get("choices"):
                    raise GroupAPIError(f"Unexpected response: {str(body)[:300]}")
                choice = data["choices"][0]
                message = choice.get("message") or {}
                content = message.get("content")
                if content is None:
                    raise GroupAPIError(f"Empty content: {str(body)[:300]}")
                return SimpleNamespace(
                    choices=[SimpleNamespace(message=SimpleNamespace(content=content,
                                                                     reasoning=message.get("reasoning_content") or message.get("reasoning")),
                                             finish_reason=choice.get("finish_reason"))],
                    usage=data.get("usage") or {},
                    model=data.get("model", model),
                    latency=time.time() - started,
                )
            except Exception as exc:  # network errors, 5xx, malformed body
                last = exc
                time.sleep(min(2 ** attempt, 30))
        raise GroupAPIError(f"Group API call failed after {self.max_retries} attempts: {last!r}")

    def list_models(self) -> Any:
        resp = self._session.get(self.base_url + "/ai/v1/models", timeout=60, verify=False)
        return resp.json()
