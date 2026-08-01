import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


@pytest.fixture()
def app_client(tmp_path, monkeypatch):
    """A fresh app with an isolated data directory per test."""
    monkeypatch.setenv("RAG_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)

    # The settings object is read at import time, so reload the whole package.
    for module in [m for m in list(sys.modules) if m == "app" or m.startswith("app.")]:
        del sys.modules[module]

    from fastapi.testclient import TestClient

    from app.config import settings
    from app.main import app

    settings.data_dir = tmp_path / "data"
    settings.ensure_dirs()

    with TestClient(app) as client:
        yield client


@pytest.fixture()
def wait_ready():
    def _wait(client, doc_id, timeout=30.0):
        import time

        deadline = time.time() + timeout
        while time.time() < deadline:
            payload = client.get(f"/api/documents/{doc_id}").json()
            if payload["status"] in {"ready", "failed"}:
                return payload
            time.sleep(0.1)
        raise AssertionError(f"document {doc_id} never finished indexing")

    return _wait
