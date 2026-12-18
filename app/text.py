"""文本处理：中文友好分词（CJK 二元组 + ASCII 词）与按段落/句子分块。"""

from __future__ import annotations

import re

_CJK = "\u4e00-\u9fff\u3400-\u4dbf"
_TOKEN_RE = re.compile(rf"[{_CJK}]+|[A-Za-z0-9]+")
_SENT_RE = re.compile(r"[^。！？!?；;.\n]+[。！？!?；;.\n]?")
_HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s+\S")


def tokenize(text: str) -> list[str]:
    """把文本切成检索词。

    - 连续汉字切成二元组（"江南烟雨" -> ["江南", "南烟", "烟雨"]），单字保留单字；
    - 连续英文字母/数字转小写后作为整词（"GPT-5" -> ["gpt", "5"]）。
    不依赖 jieba 等分词库，对中英文混排都能稳定工作。
    """
    if not text:
        return []
    tokens: list[str] = []
    for match in _TOKEN_RE.finditer(text.lower()):
        seg = match.group(0)
        if "\u4e00" <= seg[0] <= "\u9fff" or "\u3400" <= seg[0] <= "\u4dbf":
            if len(seg) == 1:
                tokens.append(seg)
            else:
                tokens.extend(seg[i : i + 2] for i in range(len(seg) - 1))
        else:
            tokens.append(seg)
    return tokens


def _split_long_paragraph(paragraph: str, max_chars: int) -> list[str]:
    """按句子切分超长段落，再对仍超长的句子做硬切。"""
    pieces: list[str] = []
    buf = ""
    for sent in _SENT_RE.findall(paragraph):
        while len(sent) > max_chars:
            if buf:
                pieces.append(buf)
                buf = ""
            pieces.append(sent[:max_chars])
            sent = sent[max_chars:]
        if buf and len(buf) + len(sent) > max_chars:
            pieces.append(buf)
            buf = ""
        buf += sent
    if buf.strip():
        pieces.append(buf)
    return pieces


def _split_sections(text: str) -> list[str]:
    """按 Markdown 标题切分章节；没有标题时整篇作为一节。

    仅由标题组成的开头（如文档大标题紧接着小节标题）会并入第一节，避免产生只含标题的空块。
    """
    lines = text.split("\n")
    if not any(_HEADING_RE.match(line) for line in lines):
        return [text]

    sections: list[str] = []
    current: list[str] = []
    has_body = False
    for line in lines:
        if _HEADING_RE.match(line) and has_body:
            sections.append("\n".join(current))
            current = [line]
            has_body = False
        else:
            current.append(line)
            if line.strip() and not _HEADING_RE.match(line):
                has_body = True
    if current and any(l.strip() for l in current):
        sections.append("\n".join(current))
    return sections


def _chunk_section(section: str, max_chars: int, overlap: int) -> list[str]:
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n|\n+", section) if p.strip()]
    pieces: list[str] = []
    for para in paragraphs:
        if len(para) <= max_chars:
            pieces.append(para)
        else:
            pieces.extend(_split_long_paragraph(para, max_chars))

    chunks: list[str] = []
    buf = ""
    for piece in pieces:
        if not buf:
            buf = piece
            continue
        if len(buf) + 1 + len(piece) <= max_chars:
            buf = buf + "\n" + piece
        else:
            chunks.append(buf)
            tail = buf[-overlap:] if overlap > 0 else ""
            if tail and len(tail) + 1 + len(piece) <= max_chars:
                buf = tail + "\n" + piece
            else:
                buf = piece
    if buf:
        chunks.append(buf)
    return chunks


def chunk_text(text: str, max_chars: int = 600, overlap: int = 80) -> list[str]:
    """把长文档切成互相略有重叠的块，便于检索时命中完整语义。

    规则：有 Markdown 标题时先按章节拆开（每块都带着所属小节标题，检索更准）；
    章节内按空行/换行拆段落，合并到不超过 max_chars，新块开头带上上一块末尾
    最多 overlap 个字符作为上下文（前提是加上后仍不超限）。
    """
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")
    if overlap < 0:
        raise ValueError("overlap must be non-negative")

    text = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not text:
        return []

    chunks: list[str] = []
    for section in _split_sections(text):
        chunks.extend(_chunk_section(section, max_chars, overlap))
    return chunks
