"""Tests for document indexing endpoint behavior."""

from __future__ import annotations

from types import SimpleNamespace

from fastapi.testclient import TestClient

from src.api import main as api_main


class DummyMetadataStore:
    """Minimal metadata store test double."""

    def __init__(self, status: str, chunk_count: int) -> None:
        self.status = status
        self.chunk_count_value = chunk_count
        self.status_updates: list[tuple[str, str]] = []

    def get_document(self, doc_id: str):  # noqa: ANN001
        return {"doc_id": doc_id, "status": self.status}

    def count_chunks(self, doc_id: str) -> int:  # noqa: ARG002
        return self.chunk_count_value

    def set_document_status(self, doc_id: str, status: str) -> None:
        self.status_updates.append((doc_id, status))


class DummyIndexer:
    """Indexer test double with call counter."""

    def __init__(self) -> None:
        self.called = 0

    def index_document(self, doc_id: str, force: bool = False):  # noqa: ANN001
        self.called += 1
        return SimpleNamespace(
            doc_id=doc_id,
            total_chunks=8,
            upserted_chunks=8 if force else 0,
            skipped_chunks=0 if force else 8,
            deleted_chunks=0,
            status="indexed",
        )


def test_index_endpoint_skips_already_indexed(monkeypatch) -> None:  # noqa: ANN001
    metadata = DummyMetadataStore(status="indexed", chunk_count=12)
    indexer = DummyIndexer()
    dummy_services = SimpleNamespace(
        metadata_store=metadata,
        get_indexer=lambda: indexer,
    )
    monkeypatch.setattr(api_main, "services", dummy_services)
    client = TestClient(api_main.app)

    response = client.post("/documents/doc-1/index")
    assert response.status_code == 200
    body = response.json()
    assert body["already_indexed"] is True
    assert body["skipped_chunks"] == 12
    assert indexer.called == 0


def test_index_endpoint_force_triggers_reindex(monkeypatch) -> None:  # noqa: ANN001
    metadata = DummyMetadataStore(status="indexed", chunk_count=12)
    indexer = DummyIndexer()
    dummy_services = SimpleNamespace(
        metadata_store=metadata,
        get_indexer=lambda: indexer,
    )
    monkeypatch.setattr(api_main, "services", dummy_services)
    client = TestClient(api_main.app)

    response = client.post("/documents/doc-1/index?force=true")
    assert response.status_code == 200
    body = response.json()
    assert body["forced"] is True
    assert body["already_indexed"] is False
    assert indexer.called == 1
    assert ("doc-1", "indexing") in metadata.status_updates
