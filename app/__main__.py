"""命令行用法：

    python -m app ingest 文件.md [--title 标题] [--source 来源]
    python -m app ask "公司差旅报销标准是多少？" [--top-k 5]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import load_settings
from .rag import answer_question
from .store import RagStore


def _read_text(path: Path) -> str:
    raw = path.read_bytes()
    for enc in ("utf-8-sig", "utf-8", "gb18030"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", "ignore")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m app", description="doc-rag-cite 命令行")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ing = sub.add_parser("ingest", help="把一个或一批 .md/.txt 文档入库")
    p_ing.add_argument("files", nargs="+", type=Path)
    p_ing.add_argument("--title", help="仅当只传一个文件时生效，默认取文件名")
    p_ing.add_argument("--source", default="")

    p_ask = sub.add_parser("ask", help="提问并打印带引用的回答")
    p_ask.add_argument("question")
    p_ask.add_argument("--top-k", type=int, default=5)
    p_ask.add_argument("--json", action="store_true", help="输出完整 JSON")

    args = parser.parse_args(argv)
    settings = load_settings()
    store = RagStore(settings.db_path, settings.max_chunk_chars, settings.chunk_overlap)

    try:
        if args.cmd == "ingest":
            for file in args.files:
                text = _read_text(file)
                title = (args.title if args.title and len(args.files) == 1 else file.stem)
                info = store.add_doc(title, text, args.source or str(file))
                state = "已存在，跳过" if info["dedup"] else ("已替换旧版本" if info["replaced"] else "已入库")
                print(f"{state}: 《{title}》 -> {info['n_chunks']} 个片段 (doc_id={info['doc_id']})")
            print(f"当前库: {store.stats()}")
            return 0

        result = answer_question(store, settings, args.question, args.top_k)
        if args.json:
            print(json.dumps(result, ensure_ascii=False, indent=2))
        else:
            print(f"[mode={result['mode']}]\n{result['answer']}\n")
            for c in result["citations"]:
                mark = "*" if c["cited"] else " "
                print(f"{mark} [{c['index']}] 《{c['title']}》 score={c['score']}  {c['snippet']}")
        return 0
    finally:
        store.close()


if __name__ == "__main__":
    sys.exit(main())
