"""Tests for hybrid retrieval and rerank pipeline."""

from __future__ import annotations

from dataclasses import dataclass

from langchain_core.documents import Document

from src.retrieval.retriever import RAGRetriever


class FakeVectorStore:
    """Test double for dense vector retrieval."""

    def dense_search(self, query: str, k: int, doc_ids=None):  # noqa: ANN001
        return [
            (
                Document(
                    page_content="Qwen embeddings are used for semantic search.",
                    metadata={"chunk_id": "c1", "doc_id": "d1", "page": 1},
                ),
                0.7,
            ),
            (
                Document(
                    page_content="LangGraph coordinates retrieval and generation steps.",
                    metadata={"chunk_id": "c2", "doc_id": "d1", "page": 2},
                ),
                0.6,
            ),
        ]

class FakeMetadataStore:
    """Test double for sparse BM25 retrieval corpus."""

    def get_chunks_for_retrieval(self, doc_ids=None):  # noqa: ANN001
        return [
            {
                "chunk_id": "c1",
                "doc_id": "d1",
                "page": 1,
                "text": "Qwen embeddings are used for semantic search.",
            },
            {
                "chunk_id": "c2",
                "doc_id": "d1",
                "page": 2,
                "text": "LangGraph coordinates retrieval and generation steps.",
            },
            {
                "chunk_id": "c3",
                "doc_id": "d1",
                "page": 3,
                "text": "BM25 retrieval helps lexical matching on exact keywords.",
            },
        ]


class FakeReranker:
    """Test double for qwen3-rerank."""

    def __init__(self) -> None:
        self.called = False

    def rerank(self, query: str, candidates: list[dict], top_n: int):  # noqa: ANN001
        self.called = True
        by_id = {candidate["chunk_id"]: dict(candidate) for candidate in candidates}
        ordered_ids = [chunk_id for chunk_id in ("c2", "c1", "c3") if chunk_id in by_id]
        reranked: list[dict] = []
        for rank, chunk_id in enumerate(ordered_ids[:top_n], start=1):
            row = by_id[chunk_id]
            row["score"] = 1.0 / rank
            row["rerank_score"] = 1.0 / rank
            reranked.append(row)
        return reranked


class EmptyReranker:
    """Reranker that should never be called."""

    def rerank(self, query: str, candidates: list[dict], top_n: int):  # noqa: ANN001
        raise AssertionError("should not be called")


class SparseOnlyVectorStore:
    """Vector store test double that returns no dense hits."""

    def dense_search(self, query: str, k: int, doc_ids=None):  # noqa: ANN001, ARG002
        return []


class ChineseMetadataStore:
    """Sparse corpus for CJK retrieval tests."""

    def get_chunks_for_retrieval(self, doc_ids=None):  # noqa: ANN001, ARG002
        return [
            {
                "chunk_id": "zh-1",
                "doc_id": "d-zh",
                "page": 1,
                "text": "系统支持中文检索和知识库问答流程。",
            },
            {
                "chunk_id": "zh-2",
                "doc_id": "d-zh",
                "page": 2,
                "text": "This chunk is about deployment details.",
            },
        ]


@dataclass
class DummySettings:
    dense_retrieval_k: int = 20
    sparse_retrieval_k: int = 20
    rrf_k: int = 60
    rrf_fused_top_n: int = 20
    final_top_k: int = 2
    enable_qwen_rerank: bool = True
    min_similarity: float = 0.0


def test_retriever_runs_hybrid_and_qwen_rerank() -> None:
    reranker = FakeReranker()
    retriever = RAGRetriever(
        settings=DummySettings(),
        vector_store=FakeVectorStore(),
        metadata_store=FakeMetadataStore(),
        reranker=reranker,
    )
    output = retriever.retrieve("How does LangGraph retrieval work?")

    assert output.dense_hits == 2
    assert output.sparse_hits == 3
    assert output.fused_hits >= 2
    assert output.reranked_hits == 2
    assert len(output.chunks) == 2
    assert output.chunks[0]["chunk_id"] == "c2"
    assert set(output.score_map.keys()) == {"c1", "c2"}
    assert reranker.called is True


@dataclass
class DummyFallbackSettings(DummySettings):
    enable_qwen_rerank: bool = False
    final_top_k: int = 1


def test_retriever_falls_back_without_qwen_rerank() -> None:
    retriever = RAGRetriever(
        settings=DummyFallbackSettings(),
        vector_store=FakeVectorStore(),
        metadata_store=FakeMetadataStore(),
        reranker=EmptyReranker(),
    )
    output = retriever.retrieve("semantic retrieval")

    assert output.reranked_hits == 1
    assert len(output.chunks) == 1


def test_retriever_supports_cjk_sparse_matching() -> None:
    retriever = RAGRetriever(
        settings=DummyFallbackSettings(),
        vector_store=SparseOnlyVectorStore(),
        metadata_store=ChineseMetadataStore(),
        reranker=EmptyReranker(),
    )

    output = retriever.retrieve("中文检索流程")

    assert output.reranked_hits == 1
    assert output.chunks[0]["chunk_id"] == "zh-1"
