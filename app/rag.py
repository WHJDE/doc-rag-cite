"""RAG 编排：检索 -> 组织引用 -> 生成回答（LLM 或抽取式兜底）。"""

from __future__ import annotations

import re
from typing import Any, Callable

from .config import Settings
from .llm import LLMError, chat_completion
from .store import RagStore

SYSTEM_PROMPT = (
    "你是一个严谨的文档问答助手。只能依据用户提供的【资料】回答问题，"
    "不要使用资料之外的知识补充事实。回答中用 [编号] 标注每句话的依据，例如 [1]。"
    "如果资料不足以回答，直接说明“资料中没有找到相关内容”，不要编造。"
    "使用与提问相同的语言回答，简洁、分点。"
)

_CITE_RE = re.compile(r"\[(\d{1,2})\]")


def _snippet(text: str, limit: int = 180) -> str:
    # 抽取式回答直接展示原文片段：去掉 Markdown 标题井号与多余空白，读起来更顺
    cleaned = re.sub(r"(?m)^\s{0,3}#{1,6}\s*", "", text)
    flat = re.sub(r"\s+", " ", cleaned).strip()
    return flat if len(flat) <= limit else flat[: limit - 1] + "…"


def build_messages(question: str, hits: list[dict[str, Any]]) -> list[dict[str, str]]:
    blocks = []
    for idx, hit in enumerate(hits, start=1):
        blocks.append(f"[{idx}] 《{hit['title']}》\n{hit['text']}")
    user = "【资料】\n" + "\n\n---\n\n".join(blocks) + f"\n\n【问题】\n{question}"
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


def extractive_answer(hits: list[dict[str, Any]]) -> str:
    lines = ["以下是从资料中检索到的相关原文片段（未配置大模型，返回抽取式结果）：", ""]
    for idx, hit in enumerate(hits[:3], start=1):
        lines.append(f"- {_snippet(hit['text'])} [{idx}]")
    return "\n".join(lines)


def answer_question(
    store: RagStore,
    settings: Settings,
    question: str,
    top_k: int = 5,
    chat_fn: Callable[[Settings, list[dict[str, str]]], str] | None = None,
) -> dict[str, Any]:
    chat_fn = chat_fn or chat_completion
    question = (question or "").strip()
    if not question:
        raise ValueError("question is required")

    hits = store.search(question, top_k=top_k)
    if not hits:
        return {
            "answer": "资料库中没有找到与这个问题相关的内容，请先添加文档或换个问法。",
            "citations": [],
            "mode": "no-hit",
        }

    mode = "extractive"
    fallback_reason = ""
    answer_text = ""

    if settings.llm_base_url:
        try:
            answer_text = chat_fn(settings, build_messages(question, hits))
            mode = "llm"
        except LLMError as exc:
            fallback_reason = str(exc)

    if mode != "llm":
        answer_text = extractive_answer(hits)

    cited = {int(n) for n in _CITE_RE.findall(answer_text) if 1 <= int(n) <= len(hits)}
    citations = [
        {
            "index": idx,
            "doc_id": hit["doc_id"],
            "chunk_id": hit["chunk_id"],
            "title": hit["title"],
            "source": hit["source"],
            "score": hit["score"],
            "snippet": _snippet(hit["text"], 160),
            "cited": idx in cited,
        }
        for idx, hit in enumerate(hits, start=1)
    ]

    result: dict[str, Any] = {"answer": answer_text, "citations": citations, "mode": mode}
    if fallback_reason:
        result["fallback_reason"] = fallback_reason
    return result
