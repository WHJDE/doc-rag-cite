"""SQLite 持久化 + 纯 Python BM25 倒排索引（零第三方依赖）。"""

from __future__ import annotations

import hashlib
import math
import sqlite3
import threading
from collections import Counter
from datetime import datetime, timezone
from typing import Any

from .text import chunk_text, tokenize

SCHEMA = """
CREATE TABLE IF NOT EXISTS docs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    title TEXT NOT NULL,
    source TEXT NOT NULL DEFAULT '',
    content_hash TEXT NOT NULL,
    created_at TEXT NOT NULL,
    n_chunks INTEGER NOT NULL,
    n_chars INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    doc_id INTEGER NOT NULL REFERENCES docs(id) ON DELETE CASCADE,
    seq INTEGER NOT NULL,
    text TEXT NOT NULL,
    length INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS terms (
    term TEXT NOT NULL,
    chunk_id INTEGER NOT NULL REFERENCES chunks(id) ON DELETE CASCADE,
    tf INTEGER NOT NULL,
    PRIMARY KEY (term, chunk_id)
);
CREATE INDEX IF NOT EXISTS idx_terms_term ON terms(term);
CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(doc_id);
"""

K1 = 1.5
B = 0.75


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class RagStore:
    def __init__(self, path: str, max_chunk_chars: int = 600, chunk_overlap: int = 80) -> None:
        self.path = str(path)
        self.max_chunk_chars = max_chunk_chars
        self.chunk_overlap = chunk_overlap
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA foreign_keys = ON")
            self._conn.executescript(SCHEMA)
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # ------------------------------------------------------------------ 写入
    def add_doc(self, title: str, content: str, source: str = "") -> dict[str, Any]:
        """入库一篇文档。标题相同视为同一篇：内容未变则跳过，变了则替换旧版本。"""
        title = (title or "").strip()
        content = (content or "").strip()
        if not title:
            raise ValueError("title is required")
        if not content:
            raise ValueError("content is required")

        digest = hashlib.sha256(content.encode("utf-8")).hexdigest()
        chunks = chunk_text(content, self.max_chunk_chars, self.chunk_overlap)
        if not chunks:
            raise ValueError("document has no indexable text")

        with self._lock:
            existing = self._conn.execute(
                "SELECT id, content_hash FROM docs WHERE title = ?", (title,)
            ).fetchall()
            for row in existing:
                if row["content_hash"] == digest:
                    return {"doc_id": row["id"], "n_chunks": len(chunks), "replaced": False, "dedup": True}

            cur = self._conn.cursor()
            for row in existing:
                cur.execute("DELETE FROM docs WHERE id = ?", (row["id"],))

            cur.execute(
                "INSERT INTO docs(title, source, content_hash, created_at, n_chunks, n_chars) VALUES (?,?,?,?,?,?)",
                (title, source or "", digest, _now(), len(chunks), len(content)),
            )
            doc_id = cur.lastrowid
            title_tokens = tokenize(title)
            for seq, text in enumerate(chunks):
                tokens = title_tokens + tokenize(text)
                cur.execute(
                    "INSERT INTO chunks(doc_id, seq, text, length) VALUES (?,?,?,?)",
                    (doc_id, seq, text, len(tokens)),
                )
                chunk_id = cur.lastrowid
                tf = Counter(tokens)
                cur.executemany(
                    "INSERT INTO terms(term, chunk_id, tf) VALUES (?,?,?)",
                    [(term, chunk_id, count) for term, count in tf.items()],
                )
            self._conn.commit()
            return {"doc_id": doc_id, "n_chunks": len(chunks), "replaced": bool(existing), "dedup": False}

    def delete_doc(self, doc_id: int) -> bool:
        with self._lock:
            cur = self._conn.execute("DELETE FROM docs WHERE id = ?", (doc_id,))
            self._conn.commit()
            return cur.rowcount > 0

    # ------------------------------------------------------------------ 查询
    def list_docs(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, title, source, created_at, n_chunks, n_chars FROM docs ORDER BY id DESC"
            ).fetchall()
        return [dict(r) for r in rows]

    def stats(self) -> dict[str, int]:
        with self._lock:
            docs = self._conn.execute("SELECT COUNT(*) FROM docs").fetchone()[0]
            chunks = self._conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
            terms = self._conn.execute("SELECT COUNT(*) FROM terms").fetchone()[0]
        return {"docs": docs, "chunks": chunks, "terms": terms}

    def search(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        """BM25 检索，返回得分最高的块。"""
        q_terms = Counter(tokenize(query))
        if not q_terms or top_k <= 0:
            return []

        with self._lock:
            total_chunks = self._conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
            if not total_chunks:
                return []
            avgdl = self._conn.execute("SELECT AVG(length) FROM chunks").fetchone()[0] or 1.0

            matches: dict[str, list[tuple[int, int]]] = {}
            for term in q_terms:
                rows = self._conn.execute(
                    "SELECT chunk_id, tf FROM terms WHERE term = ?", (term,)
                ).fetchall()
                if rows:
                    matches[term] = [(r["chunk_id"], r["tf"]) for r in rows]

            if not matches:
                return []

            candidate_ids = sorted({cid for pairs in matches.values() for cid, _ in pairs})
            placeholders = ",".join("?" * len(candidate_ids))
            lengths = {
                r["id"]: r["length"]
                for r in self._conn.execute(
                    f"SELECT id, length FROM chunks WHERE id IN ({placeholders})", candidate_ids
                ).fetchall()
            }

            scores: dict[int, float] = {cid: 0.0 for cid in candidate_ids}
            for term, pairs in matches.items():
                df = len(pairs)
                idf = math.log(1.0 + (total_chunks - df + 0.5) / (df + 0.5))
                qtf = q_terms[term]
                for chunk_id, tf in pairs:
                    dl = lengths.get(chunk_id) or 1
                    denom = tf + K1 * (1.0 - B + B * dl / avgdl)
                    scores[chunk_id] += qtf * idf * (tf * (K1 + 1.0)) / denom

            ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k]
            hits: list[dict[str, Any]] = []
            for chunk_id, score in ranked:
                row = self._conn.execute(
                    """SELECT c.id AS chunk_id, c.doc_id AS doc_id, c.seq AS seq, c.text AS text,
                              d.title AS title, d.source AS source
                       FROM chunks c JOIN docs d ON d.id = c.doc_id WHERE c.id = ?""",
                    (chunk_id,),
                ).fetchone()
                if row:
                    hit = dict(row)
                    hit["score"] = round(score, 4)
                    hits.append(hit)
            return hits
