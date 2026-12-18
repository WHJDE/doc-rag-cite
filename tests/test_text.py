import pytest

from app.text import chunk_text, tokenize


def test_tokenize_chinese_bigrams():
    assert tokenize("江南烟雨") == ["江南", "南烟", "烟雨"]


def test_tokenize_single_cjk_char():
    assert tokenize("雨") == ["雨"]


def test_tokenize_mixed_lowercases_and_splits_ascii():
    assert tokenize("GPT-5 模型 v2") == ["gpt", "5", "模型", "v2"]


def test_tokenize_empty():
    assert tokenize("") == []
    assert tokenize("，。！？ \n") == []


def test_chunk_short_text_is_single_chunk():
    chunks = chunk_text("这是一段很短的说明。", max_chars=200)
    assert chunks == ["这是一段很短的说明。"]


def test_chunk_empty_text():
    assert chunk_text("   \n\n  ") == []


def test_chunk_respects_max_chars_and_covers_all_paragraphs():
    paras = [f"第{i}段：" + "内容" * 30 + "。" for i in range(6)]
    chunks = chunk_text("\n\n".join(paras), max_chars=160, overlap=0)
    assert len(chunks) > 1
    assert all(len(c) <= 160 for c in chunks)
    joined = "\n".join(chunks)
    for i in range(6):
        assert f"第{i}段" in joined


def test_chunk_overlap_carries_tail():
    paras = ["甲" * 60, "乙" * 60, "丙" * 60]
    chunks = chunk_text("\n\n".join(paras), max_chars=100, overlap=20)
    assert len(chunks) == 3
    assert chunks[1].startswith("甲" * 20)
    assert chunks[2].startswith("乙" * 20)
    assert all(len(c) <= 100 for c in chunks)


def test_chunk_splits_single_long_paragraph_by_sentence():
    text = "。".join(f"句子{i}说的是一个完整的意思" for i in range(40)) + "。"
    chunks = chunk_text(text, max_chars=100, overlap=0)
    assert len(chunks) > 3
    assert all(len(c) <= 100 for c in chunks)
    assert chunks[0].startswith("句子0")
    assert "句子39" in chunks[-1]


def test_chunk_hard_splits_without_punctuation():
    text = "字" * 250
    chunks = chunk_text(text, max_chars=100, overlap=0)
    assert [len(c) for c in chunks] == [100, 100, 50]


def test_chunk_splits_markdown_sections_and_keeps_headings():
    text = "# 手册\n\n## 差旅\n出差住宿标准 600 元。\n\n## 年假\n入职满一年 5 天年假。"
    chunks = chunk_text(text, max_chars=200)
    assert len(chunks) == 2
    assert chunks[0].startswith("# 手册")
    assert "差旅" in chunks[0] and "600" in chunks[0]
    assert chunks[1].startswith("## 年假") and "5 天" in chunks[1]
    assert "600" not in chunks[1]


def test_chunk_heading_only_document_is_single_chunk():
    assert chunk_text("# 只有标题", max_chars=100) == ["# 只有标题"]


def test_chunk_invalid_args():
    with pytest.raises(ValueError):
        chunk_text("abc", max_chars=0)
    with pytest.raises(ValueError):
        chunk_text("abc", overlap=-1)
