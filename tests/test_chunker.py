"""Tests for deterministic chunking behavior."""

from __future__ import annotations

from dataclasses import dataclass

from langchain_core.documents import Document

from src.ingest.chunker import split_into_chunks


@dataclass
class DummySettings:
    chunk_size: int = 80
    chunk_overlap: int = 20


def test_split_into_chunks_is_deterministic() -> None:
    pages = [
        Document(
            page_content=(
                "LangGraph orchestrates stateful workflows for RAG systems. "
                "This paragraph is intentionally long so splitting creates multiple chunks."
            ),
            metadata={"doc_id": "doc-1", "page": 1},
        )
    ]

    first = split_into_chunks(pages, settings=DummySettings())
    second = split_into_chunks(pages, settings=DummySettings())

    assert first
    assert [chunk.chunk_id for chunk in first] == [chunk.chunk_id for chunk in second]
    assert [chunk.char_start for chunk in first] == [chunk.char_start for chunk in second]
    assert all(chunk.doc_id == "doc-1" for chunk in first)
