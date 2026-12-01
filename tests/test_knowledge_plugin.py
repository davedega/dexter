"""Exercise the host-owned optional plugin installation without model downloads."""

from importlib.metadata import PackageNotFoundError, version

import pytest
from fastapi.testclient import TestClient

from dexter.plugins import discover_plugins
from dexter.runtime import build_app


def test_installed_knowledge_plugin_routes_through_host(monkeypatch) -> None:
    try:
        version("dega-dexter-knowledge-base")
    except PackageNotFoundError:
        pytest.skip("Install the host knowledge extra to test the real plugin")

    from dega_knowledge.models import DocumentChunk, SearchResult
    from dega_knowledge.pipeline import KnowledgePipeline

    calls = []

    def search(self, query, limit=5):
        calls.append(query)
        return [SearchResult(DocumentChunk("id", "Evidence.", "book.pdf", 7, 0, "sha"), 0.1)]

    class FakeEmbeddings:
        def __init__(self, config):
            pass

    class FakeStore:
        def __init__(self, config):
            pass

    monkeypatch.setattr("dega_knowledge.cli.LocalEmbeddings", FakeEmbeddings)
    monkeypatch.setattr("dega_knowledge.cli.ChromaVectorStore", FakeStore)
    monkeypatch.setattr(KnowledgePipeline, "search", search)
    monkeypatch.setenv("DEXTER_PLUGIN_ALLOWLIST", "dega-knowledge-base")
    plugins = discover_plugins(["dega-knowledge-base"])
    assert plugins[0].manifest.name == "dega-knowledge-base"
    with TestClient(build_app()) as client:
        session = client.post("/api/chat/session").json()
        result = client.post(
            "/api/chat", json={**session, "message": "Search the book", "language": "en"}
        )
    assert result.status_code == 200
    assert result.json()["intent"] == "document_question"
    assert result.json()["data"]["citations"][0]["page"] == 7
    assert calls == ["Search the book"]
