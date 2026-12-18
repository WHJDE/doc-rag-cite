"""环境变量配置。所有配置都有可用默认值：不配 LLM 也能以抽取式模式工作。"""

from __future__ import annotations

import os
from dataclasses import dataclass, field


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


@dataclass
class Settings:
    db_path: str = field(default_factory=lambda: os.environ.get("RAG_DB", "rag.sqlite3"))
    max_chunk_chars: int = field(default_factory=lambda: _env_int("RAG_MAX_CHUNK_CHARS", 600))
    chunk_overlap: int = field(default_factory=lambda: _env_int("RAG_CHUNK_OVERLAP", 80))
    # 任何 OpenAI 兼容的 /chat/completions 端点：DeepSeek、通义、智谱、vLLM、Ollama…
    # 留空则退化为抽取式回答（只返回原文片段 + 引用编号）。
    llm_base_url: str = field(default_factory=lambda: os.environ.get("RAG_LLM_BASE_URL", "").strip())
    llm_api_key: str = field(default_factory=lambda: os.environ.get("RAG_LLM_API_KEY", "").strip())
    llm_model: str = field(default_factory=lambda: os.environ.get("RAG_LLM_MODEL", "gpt-4o-mini"))
    llm_timeout: float = field(default_factory=lambda: _env_float("RAG_LLM_TIMEOUT", 30.0))
    llm_enabled: bool = field(default_factory=lambda: bool(os.environ.get("RAG_LLM_BASE_URL", "").strip()))


def load_settings() -> Settings:
    return Settings()
