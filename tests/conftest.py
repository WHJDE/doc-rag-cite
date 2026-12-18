import os
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# app.main 在导入时会按默认配置建一个库，这里把它指到临时目录，避免污染工作区
os.environ.setdefault("RAG_DB", os.path.join(tempfile.mkdtemp(prefix="rag-test-"), "default.sqlite3"))

from app.config import Settings  # noqa: E402
from app.main import create_app  # noqa: E402
from app.store import RagStore  # noqa: E402


@pytest.fixture()
def store(tmp_path):
    s = RagStore(str(tmp_path / "rag.sqlite3"))
    yield s
    s.close()


@pytest.fixture()
def settings(tmp_path):
    return Settings(db_path=str(tmp_path / "api.sqlite3"), llm_base_url="")


@pytest.fixture()
def client(settings):
    from fastapi.testclient import TestClient

    app = create_app(settings)
    with TestClient(app) as c:
        yield c
