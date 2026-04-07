"""Tests for SQLite metadata persistence."""

from __future__ import annotations

from pathlib import Path

from src.storage.metadata_store import MetadataStore


def test_metadata_store_upsert_and_list_chunks(tmp_path: Path) -> None:
    db_path = tmp_path / "metadata.sqlite3"
    store = MetadataStore(db_path)

    store.upsert_document(
        doc_id="doc-1",
        filename="demo.pdf",
        file_path="/tmp/demo.pdf",
        file_hash="abc123",
        status="uploaded",
    )
    document = store.get_document("doc-1")
    assert document is not None
    assert document["filename"] == "demo.pdf"

    store.upsert_chunks(
        [
            {
                "chunk_id": "chunk-1",
                "doc_id": "doc-1",
                "page": 1,
                "char_start": 0,
                "char_end": 50,
                "section_hint": "intro",
                "content_hash": "hash-1",
                "text": "First chunk text",
            },
            {
                "chunk_id": "chunk-2",
                "doc_id": "doc-1",
                "page": 1,
                "char_start": 51,
                "char_end": 120,
                "section_hint": "details",
                "content_hash": "hash-2",
                "text": "Second chunk text",
            },
        ]
    )

    chunks = store.list_chunks("doc-1")
    assert len(chunks) == 2
    assert store.count_chunks("doc-1") == 2

    docs = store.list_documents()
    assert len(docs) == 1
    assert docs[0]["doc_id"] == "doc-1"
    assert docs[0]["chunk_count"] == 2

    hash_map = store.get_chunk_hash_map("doc-1")
    assert hash_map["chunk-1"] == "hash-1"

    store.delete_chunks(["chunk-2"])
    assert store.count_chunks("doc-1") == 1
