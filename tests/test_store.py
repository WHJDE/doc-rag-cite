import pytest

from app.store import RagStore

DOC_REIMBURSE = (
    "员工出差期间，一线城市住宿标准为每晚 600 元，其他城市为每晚 400 元。\n\n"
    "报销需在返程后 7 个工作日内提交发票，超期需要部门负责人审批。"
)
DOC_LEAVE = "员工入职满一年可享受 5 天带薪年假，满三年 10 天，满十年 15 天。"
DOC_OVERTIME = "工作日加班按 1.5 倍工资计算，周末加班可安排调休，法定节假日按 3 倍工资计算。"


@pytest.fixture()
def filled(store):
    store.add_doc("差旅报销制度", DOC_REIMBURSE, source="handbook.md")
    store.add_doc("年假制度", DOC_LEAVE)
    store.add_doc("加班制度", DOC_OVERTIME)
    return store


def test_add_doc_indexes_chunks(filled):
    info = filled.stats()
    assert info["docs"] == 3
    assert info["chunks"] >= 3
    assert info["terms"] > 20


def test_add_same_title_same_content_is_deduped(store):
    first = store.add_doc("制度", "内容一。")
    second = store.add_doc("制度", "内容一。")
    assert second["dedup"] is True
    assert second["doc_id"] == first["doc_id"]
    assert store.stats()["docs"] == 1


def test_add_same_title_new_content_replaces(store):
    first = store.add_doc("制度", "旧的报销标准是 300 元。")
    second = store.add_doc("制度", "新的报销标准是 800 元。")
    assert second["replaced"] is True and second["dedup"] is False
    assert store.stats()["docs"] == 1
    assert store.search("300") == []
    hits = store.search("报销标准")
    assert hits and "800" in hits[0]["text"]


def test_add_doc_validation(store):
    with pytest.raises(ValueError):
        store.add_doc("", "正文")
    with pytest.raises(ValueError):
        store.add_doc("标题", "   ")


def test_search_chinese_question_hits_right_doc(filled):
    hits = filled.search("出差住宿标准是多少？")
    assert hits
    assert hits[0]["title"] == "差旅报销制度"
    assert "600 元" in hits[0]["text"]
    assert hits[0]["score"] > 0


def test_search_english_and_mixed(filled):
    filled.add_doc("API Gateway", "The gateway supports API key rotation and quota limits for GPT models.")
    hits = filled.search("怎么 rotation API key")
    assert hits and hits[0]["title"] == "API Gateway"


def test_search_ranks_more_relevant_higher(store):
    store.add_doc("A", "报销流程：报销需要发票。")
    store.add_doc("B", "报销报销报销，报销单据要齐全，报销很快。")
    hits = store.search("报销")
    assert hits[0]["title"] == "B"


def test_search_matches_title(filled):
    hits = filled.search("差旅报销制度")
    assert hits and hits[0]["title"] == "差旅报销制度"


def test_search_no_match_and_empty_query(filled):
    assert filled.search("量子纠缠") == []
    assert filled.search("") == []
    assert filled.search("报销", top_k=0) == []


def test_search_top_k_limits_result(tmp_path):
    small = RagStore(str(tmp_path / "k.sqlite3"), max_chunk_chars=80, chunk_overlap=0)
    try:
        small.add_doc("长文", "\n\n".join(f"第{i}节：报销流程说明，需要发票。" for i in range(10)))
        hits = small.search("报销", top_k=2)
        assert len(hits) == 2
        scores = [h["score"] for h in hits]
        assert scores == sorted(scores, reverse=True)
        assert len(small.search("报销", top_k=10)) > 2
    finally:
        small.close()


def test_delete_doc_removes_index(store):
    info = store.add_doc("临时文档", "这是一段关于独特关键词 蓝鲸计划 的说明。")
    assert store.search("蓝鲸计划")
    assert store.delete_doc(info["doc_id"]) is True
    assert store.delete_doc(info["doc_id"]) is False
    assert store.search("蓝鲸计划") == []
    assert store.stats()["docs"] == 0


def test_persistence_across_reopen(tmp_path):
    path = str(tmp_path / "persist.sqlite3")
    s1 = RagStore(path)
    s1.add_doc("差旅报销制度", DOC_REIMBURSE)
    s1.close()

    s2 = RagStore(path)
    try:
        hits = s2.search("住宿标准")
        assert hits and hits[0]["title"] == "差旅报销制度"
        assert s2.list_docs()[0]["title"] == "差旅报销制度"
    finally:
        s2.close()


def test_list_docs_newest_first(filled):
    docs = filled.list_docs()
    assert [d["title"] for d in docs] == ["加班制度", "年假制度", "差旅报销制度"]
    assert all(d["n_chunks"] >= 1 for d in docs)
