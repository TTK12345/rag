"""Vector store wrapper based on Chroma."""

from __future__ import annotations

from typing import Iterable

from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document


class VectorStore:
    """Thin wrapper over Chroma for add/search/delete operations."""

    def __init__(self, persist_directory: str, embedding_model: object) -> None:
        self._store = Chroma(
            collection_name="pdf_rag_chunks",
            embedding_function=embedding_model,
            persist_directory=persist_directory,
        )

    def upsert_documents(self, documents: list[Document], ids: list[str]) -> None:
        """Insert or update vector entries with deterministic ids."""
        if not documents:
            return
        self._store.add_documents(documents=documents, ids=ids)

    def delete(self, ids: list[str]) -> None:
        """Delete vectors by chunk ids."""
        if not ids:
            return
        self._store.delete(ids=ids)

    def dense_search(
        self,
        query: str,
        k: int,
        doc_ids: Iterable[str] | None = None,
    ) -> list[tuple[Document, float]]:
        """Return top-k dense retrieval results with relevance scores."""
        raw_hits = self._store.similarity_search_with_relevance_scores(query, k=max(k * 2, k))
        if not doc_ids:
            return raw_hits[:k]
        allowed = set(doc_ids)
        filtered = [hit for hit in raw_hits if hit[0].metadata.get("doc_id") in allowed]
        return filtered[:k]

    def mmr_search(
        self,
        query: str,
        k: int,
        fetch_k: int,
        lambda_mult: float,
        doc_ids: Iterable[str] | None = None,
    ) -> list[Document]:
        """Return diversified chunks via MMR."""
        mmr_docs = self._store.max_marginal_relevance_search(
            query=query,
            k=max(k * 2, k),
            fetch_k=max(fetch_k * 2, fetch_k),
            lambda_mult=lambda_mult,
        )
        if not doc_ids:
            return mmr_docs[:k]
        allowed = set(doc_ids)
        filtered = [doc for doc in mmr_docs if doc.metadata.get("doc_id") in allowed]
        return filtered[:k]
