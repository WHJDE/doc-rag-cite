"""极简 OpenAI 兼容 /chat/completions 客户端（只用标准库 urllib）。"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any

from .config import Settings


class LLMError(RuntimeError):
    """调用大模型失败（网络、鉴权、响应格式等），调用方应降级为抽取式回答。"""


def chat_completion(settings: Settings, messages: list[dict[str, str]]) -> str:
    url = settings.llm_base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": settings.llm_model,
        "messages": messages,
        "temperature": 0.2,
        "stream": False,
    }
    headers = {"Content-Type": "application/json"}
    if settings.llm_api_key:
        headers["Authorization"] = f"Bearer {settings.llm_api_key}"

    req = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST"
    )
    try:
        with urllib.request.urlopen(req, timeout=settings.llm_timeout) as resp:
            data: Any = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = ""
        try:
            body = exc.read().decode("utf-8", "ignore")[:200]
        except Exception:  # pragma: no cover - 读取失败体失败时忽略
            pass
        raise LLMError(f"HTTP {exc.code}: {body}") from exc
    except Exception as exc:  # 超时、DNS、证书等
        raise LLMError(str(exc)) from exc

    try:
        content = data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise LLMError("unexpected response shape") from exc
    if not isinstance(content, str):
        raise LLMError("empty completion content")
    return content.strip()
