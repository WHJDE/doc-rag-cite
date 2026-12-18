import pytest
from fastapi.testclient import TestClient

import app.rag as rag
from app.config import Settings
from app.llm import LLMError
from app.main import create_app

DOC = (
    "员工出差期间，一线城市住宿标准为每晚 600 元，其他城市为每晚 400 元。\n\n"
    "报销需在返程后 7 个工作日内提交发票，超期需要部门负责人审批。"
)


def _add(client, title="差旅报销制度", content=DOC):
    return client.post("/v1/docs", json={"title": title, "content": content, "source": "handbook.md"})


def test_healthz_reports_extractive_mode(client):
    body = client.get("/healthz").json()
    assert body["status"] == "ok"
    assert body["llm"] == "extractive-fallback"
    assert body["docs"] == 0


def test_index_page_is_served(client):
    res = client.get("/")
    assert res.status_code == 200
    assert "doc-rag-cite" in res.text


def test_ingest_list_and_delete(client):
    res = _add(client)
    assert res.status_code == 201
    data = res.json()
    assert data["n_chunks"] >= 1 and data["dedup"] is False

    dup = _add(client).json()
    assert dup["dedup"] is True and dup["doc_id"] == data["doc_id"]

    listing = client.get("/v1/docs").json()
    assert listing["total"] == 1
    assert listing["items"][0]["title"] == "差旅报销制度"

    assert client.delete(f"/v1/docs/{data['doc_id']}").status_code == 200
    assert client.delete(f"/v1/docs/{data['doc_id']}").status_code == 404
    assert client.get("/v1/docs").json()["total"] == 0


def test_ask_extractive_returns_citations(client):
    _add(client)
    res = client.post("/v1/ask", json={"question": "一线城市住宿标准是多少？"})
    assert res.status_code == 200
    body = res.json()
    assert body["mode"] == "extractive"
    assert body["question"] == "一线城市住宿标准是多少？"
    assert "[1]" in body["answer"]
    assert body["citations"]
    first = body["citations"][0]
    assert first["index"] == 1
    assert first["title"] == "差旅报销制度"
    assert "600" in first["snippet"]
    assert first["cited"] is True
    assert first["score"] > 0


def test_ask_without_docs_is_no_hit(client):
    body = client.post("/v1/ask", json={"question": "住宿标准是多少？"}).json()
    assert body["mode"] == "no-hit"
    assert body["citations"] == []
    assert "没有找到" in body["answer"]


def test_ask_question_not_in_corpus_is_no_hit(client):
    _add(client)
    body = client.post("/v1/ask", json={"question": "量子计算机的散热方案？"}).json()
    assert body["mode"] == "no-hit"


def test_request_validation(client):
    assert client.post("/v1/ask", json={"question": ""}).status_code == 422
    assert client.post("/v1/ask", json={"question": "x", "top_k": 0}).status_code == 422
    assert client.post("/v1/ask", json={"question": "x", "top_k": 99}).status_code == 422
    assert client.post("/v1/docs", json={"title": "标题", "content": ""}).status_code == 422
    assert client.post("/v1/docs", json={"title": "   ", "content": "正文"}).status_code == 400


def _llm_client(tmp_path):
    settings = Settings(db_path=str(tmp_path / "llm.sqlite3"), llm_base_url="http://llm.local/v1")
    return TestClient(create_app(settings))


def test_llm_mode_uses_model_answer_and_marks_cited(tmp_path, monkeypatch):
    captured = {}

    def fake_chat(settings, messages):
        captured["messages"] = messages
        captured["model"] = settings.llm_model
        return "一线城市住宿标准为每晚 600 元[1]。"

    monkeypatch.setattr(rag, "chat_completion", fake_chat)
    with _llm_client(tmp_path) as client:
        _add(client)
        _add(client, "补充规定", "其他城市住宿补贴为每天 200 元，报销需提供发票。")
        body = client.post("/v1/ask", json={"question": "一线城市住宿标准是多少？"}).json()

    assert body["mode"] == "llm"
    assert "600 元[1]" in body["answer"]
    assert body["citations"][0]["title"] == "差旅报销制度"
    assert body["citations"][0]["cited"] is True
    assert body["citations"][1]["cited"] is False
    assert "fallback_reason" not in body
    joined = "\n".join(m["content"] for m in captured["messages"])
    assert "一线城市住宿标准是多少？" in joined
    assert "[1] 《差旅报销制度》" in joined
    assert captured["messages"][0]["role"] == "system"


def test_llm_failure_falls_back_to_extractive(tmp_path, monkeypatch):
    def boom(settings, messages):
        raise LLMError("connection refused")

    monkeypatch.setattr(rag, "chat_completion", boom)
    with _llm_client(tmp_path) as client:
        _add(client)
        body = client.post("/v1/ask", json={"question": "一线城市住宿标准是多少？"}).json()

    assert body["mode"] == "extractive"
    assert "connection refused" in body["fallback_reason"]
    assert "[1]" in body["answer"]
    assert body["citations"][0]["cited"] is True


def test_rag_direct_llm_answer_without_citations(tmp_path, monkeypatch):
    def fake_chat(settings, messages):
        return "住宿标准是每晚 600 元。"

    monkeypatch.setattr(rag, "chat_completion", fake_chat)
    settings = Settings(db_path=str(tmp_path / "direct.sqlite3"), llm_base_url="http://llm.local/v1")
    with TestClient(create_app(settings)) as client:
        _add(client)
        store = client.app.state.store
        result = rag.answer_question(store, settings, "住宿标准")
    assert result["mode"] == "llm"
    assert all(c["cited"] is False for c in result["citations"])
    assert result["citations"]
