# doc-rag-cite

[![tests](https://github.com/WHJDE/doc-rag-cite/actions/workflows/ci.yml/badge.svg)](https://github.com/WHJDE/doc-rag-cite/actions/workflows/ci.yml)
[![python](https://img.shields.io/badge/python-3.10%2B-3776ab)](https://www.python.org/)
[![license](https://img.shields.io/badge/license-MIT-green)](LICENSE)

**带引用溯源的中文文档 RAG 问答服务**：把 Markdown / 纯文本资料切块建索引，提问时用 BM25 检索相关片段，再让大模型**只依据这些片段**回答，并在每句话后标注 `[1]` `[2]`，前端可点击编号跳回原文。

> 不配任何大模型也能用：自动降级为「抽取式回答」，只返回原文片段 + 引用编号，零成本、零幻觉。
> 配置任何 OpenAI 兼容端点（DeepSeek、通义千问、智谱、Moonshot、vLLM、Ollama）即可升级成自然语言回答。

> **English summary**: A document QA service for Chinese that cites its sources. Markdown-aware chunking, CJK bigram BM25 retrieval on SQLite, answers verified against `[n]` citations via any OpenAI-compatible LLM (extractive fallback with zero config), FastAPI API + single-page UI, 36 tests.

## 为什么是它

企业知识库、客服 FAQ、内部制度问答这类外包需求里，客户最担心的不是“答不出来”，而是**“答错了还编得像真的”**。这个项目把“可验证”放在第一位：

- **每条结论都能溯源**：回答里的 `[n]` 对应页面下方的原文片段（文档标题、片段、相关度分数），并标出该片段是否被引用；
- **数据不出内网**：默认零外部依赖（FastAPI 之外只有 SQLite 标准库），大模型端点自己配，不配就纯本地；
- **中文友好**：不依赖 jieba，汉字按二元组（bigram）切词，对“报销标准”“年假延期”这类词命中稳定；
- **Markdown 感知分块**：先按 `#` 标题切章节再切段落，每块都带小节标题，长文档也能定位到具体条款。

## 界面

![doc-rag-cite 界面：提问后回答带 [1] 引用，下方列出引用来源与相关度](docs/screenshot.png)

启动后打开 `http://127.0.0.1:8000/`：左侧添加文档 / 管理文档库，右侧提问，回答中的引用编号可点击定位到下方原文卡片。

## 快速开始

```bash
pip install -r requirements.txt

# 1) 用命令行先体验一下（无需起服务）
python -m app ingest examples/employee-handbook.md
python -m app ask "一线城市出差住宿每晚能报多少？"
python -m app ask "周末加班怎么算？" --json

# 2) 启动 Web 服务与单页界面
uvicorn app.main:app --port 8000
# 浏览器打开 http://127.0.0.1:8000/
```

用 API 调用：

```bash
# 入库（标题相同视为同一篇：内容没变自动跳过，变了替换旧版本）
curl -X POST http://127.0.0.1:8000/v1/docs \
  -H "Content-Type: application/json" \
  -d '{"title":"差旅报销制度","content":"一线城市住宿标准为每晚 600 元……","source":"handbook.md"}'

# 提问
curl -X POST http://127.0.0.1:8000/v1/ask \
  -H "Content-Type: application/json" \
  -d '{"question":"一线城市住宿标准是多少？","top_k":5}'
```

返回示例（抽取式模式，未配置大模型）：

```json
{
  "question": "一线城市住宿标准是多少？",
  "answer": "以下是从资料中检索到的相关原文片段（未配置大模型，返回抽取式结果）：\n\n- ## 差旅与报销 员工出差期间，一线城市住宿标准为每晚 600 元… [1]",
  "citations": [
    {
      "index": 1, "doc_id": 1, "chunk_id": 1, "title": "员工手册",
      "source": "handbook.md", "score": 6.9263,
      "snippet": "## 差旅与报销 员工出差期间，一线城市住宿标准为每晚 600 元…",
      "cited": true
    }
  ],
  "mode": "extractive"
}
```

## 接入大模型

任何兼容 `POST {base_url}/chat/completions` 的服务都可以，通过环境变量配置：

```bash
export RAG_LLM_BASE_URL="https://api.deepseek.com/v1"
export RAG_LLM_API_KEY="sk-..."
export RAG_LLM_MODEL="deepseek-chat"
uvicorn app.main:app --port 8000
```

| 环境变量 | 默认值 | 说明 |
|---|---|---|
| `RAG_DB` | `rag.sqlite3` | SQLite 文件路径，存文档、片段和倒排索引 |
| `RAG_LLM_BASE_URL` | 空 | OpenAI 兼容端点；留空 = 抽取式模式 |
| `RAG_LLM_API_KEY` | 空 | 模型密钥（本地 Ollama 可不填） |
| `RAG_LLM_MODEL` | `gpt-4o-mini` | 模型名 |
| `RAG_LLM_TIMEOUT` | `30` | 模型请求超时（秒） |
| `RAG_MAX_CHUNK_CHARS` | `600` | 单个片段最大字符数 |
| `RAG_CHUNK_OVERLAP` | `80` | 相邻片段重叠字符数 |

**容错**：模型超时、鉴权失败或返回格式异常时不会 500，而是自动降级为抽取式回答，并在响应里带上 `mode: "extractive"` 与 `fallback_reason`，前端也会提示。

## API 一览

| 方法 | 路径 | 说明 |
|---|---|---|
| `GET` | `/healthz` | 服务状态、当前模式、文档/片段/词项数量 |
| `POST` | `/v1/docs` | 入库文档：`{title, content, source?}` → `{doc_id, n_chunks, replaced, dedup}` |
| `GET` | `/v1/docs` | 文档列表（含片段数、字数） |
| `DELETE` | `/v1/docs/{doc_id}` | 删除文档并同步清理索引 |
| `POST` | `/v1/ask` | 提问：`{question, top_k?}` → `{answer, citations, mode, ...}` |
| `GET` | `/` | 单页界面 |

## 工作原理

```
文档 ──► 分块 ──► 分词(CJK bigram + ASCII 词) ──► 倒排索引(terms 表)
          │                                          │
          └─ 按 Markdown 标题分章节、段落合并、重叠   ▼
问题 ──► 分词 ──► BM25(k1=1.5, b=0.75) 打分 ──► Top-K 片段
                                                    │
                          ┌── 未配置 LLM：抽取前 3 条原文 + [n] 标注
                          └── 配置 LLM：拼接 [1]..[n] 资料 → 模型回答 → 校验引用了哪些编号
```

- **分词**（`app/text.py`）：连续汉字切二元组，英文数字转小写整词，不引入分词库；
- **分块**：先按 `#` 标题分章节（大标题并入第一节），章节内按段落合并、句子切分、硬切兜底，附带重叠；
- **索引**（`app/store.py`）：`docs / chunks / terms` 三张表，文档标题也会参与索引，所以问标题也能命中；`DELETE` 依赖外键级联清理；
- **回答**（`app/rag.py`）：系统提示词要求“只能依据资料、用 `[n]` 标注、资料不足就说不知道”；拿到回答后用正则校验引用了哪些编号，回填到 `citations[].cited`。

## 测试

```bash
pip install -r requirements-dev.txt
pytest -q
# 36 passed
```

覆盖范围：分词与分块的边界用例（超长段落、无标点硬切、重叠、Markdown 分节）、BM25 排序与替换/删除/持久化、API 校验与错误码、LLM 成功/降级/未引用标注。

## 目录结构

```
app/
  config.py   环境变量配置
  text.py     分词 + 分块
  store.py    SQLite 持久化 + BM25
  llm.py      OpenAI 兼容客户端（urllib）
  rag.py      检索 → 提示词 → 回答 → 引用标注
  main.py     FastAPI 路由与静态页
  __main__.py 命令行：python -m app ingest / ask
static/index.html  零构建单页界面
examples/employee-handbook.md  示例文档
tests/              36 个 pytest 用例
```

## 已知边界与可扩展方向

- 检索是**词面匹配（BM25）**，对同义词、跨段推理不如向量检索；可加一路 embedding 做混合召回（接口已预留 `top_k` 与分数）；
- 暂不支持 PDF / Word 解析（`.md` `.txt` 可用，前端可直接粘贴文本）；
- 单机 SQLite，适合几千到几万片段的中小知识库；更大规模建议换 PostgreSQL（表结构可直接迁移）；
- 生产部署请自行在网关层加鉴权与限流。

## License

MIT
