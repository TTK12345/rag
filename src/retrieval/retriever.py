"""Hybrid retrieval with dense, BM25, RRF, and qwen3 rerank."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import re
from dataclasses import dataclass
from typing import Any

from rank_bm25 import BM25Okapi

from src.config.settings import Settings
from src.providers.qwen import QwenTextReranker
from src.storage.metadata_store import MetadataStore
from src.storage.vector_store import VectorStore


@dataclass(slots=True)
class RetrievalOutput:
    """Output from retrieval stage."""

    chunks: list[dict]
    dense_hits: int
    sparse_hits: int
    fused_hits: int
    reranked_hits: int
    score_map: dict[str, float]


class RAGRetriever:
    """Hybrid retriever: dense + BM25 -> RRF -> qwen3-rerank."""

    def __init__(
        self,
        settings: Settings,
        vector_store: VectorStore,
        metadata_store: MetadataStore,
        reranker: QwenTextReranker | None = None,
    ) -> None:
        self.settings = settings
        self.vector_store = vector_store
        self.metadata_store = metadata_store
        self.reranker = reranker

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        ascii_tokens = re.findall(r"[a-zA-Z0-9]+", text.lower())
        cjk_tokens: list[str] = []

        # Use character and bigram tokens so BM25 remains useful for CJK text
        # without adding an external tokenizer dependency.
        for span in re.findall(r"[\u3400-\u4dbf\u4e00-\u9fff]+", text):
            chars = [char for char in span if not char.isspace()]
            cjk_tokens.extend(chars)
            cjk_tokens.extend(
                "".join(chars[index : index + 2]) for index in range(len(chars) - 1)
            )
        return ascii_tokens + cjk_tokens

    def _token_overlap(self, query: str, text: str) -> float:
        query_tokens = set(self._tokenize(query))
        if not query_tokens:
            return 0.0
        text_tokens = set(self._tokenize(text))
        return len(query_tokens.intersection(text_tokens)) / len(query_tokens)

    def _dense_retrieve(self, query: str, doc_ids: list[str] | None) -> list[dict[str, Any]]:
        hits = self.vector_store.dense_search(
            query=query,
            k=self.settings.dense_retrieval_k,
            doc_ids=doc_ids,
        )
        candidates: list[dict[str, Any]] = []
        for rank, (doc, score) in enumerate(hits, start=1):
            chunk_id = str(doc.metadata.get("chunk_id", ""))
            if not chunk_id:
                continue
            candidates.append(
                {
                    "chunk_id": chunk_id,
                    "doc_id": str(doc.metadata.get("doc_id", "")),
                    "page": int(doc.metadata.get("page", 0)),
                    "text": doc.page_content,
                    "score": float(score),
                    "dense_score": float(score),
                    "dense_rank": rank,
                }
            )
        return candidates

    def _bm25_retrieve(self, query: str, doc_ids: list[str] | None) -> list[dict[str, Any]]:
        rows = self.metadata_store.get_chunks_for_retrieval(doc_ids=doc_ids)
        if not rows:
            return []

        corpus_tokens = [self._tokenize(str(row.get("text", ""))) for row in rows]
        if not any(corpus_tokens):
            return []

        bm25 = BM25Okapi(corpus_tokens)
        query_tokens = self._tokenize(query)
        if not query_tokens:
            return []

        scores = bm25.get_scores(query_tokens)
        indexed = list(enumerate(scores))
        indexed.sort(key=lambda item: float(item[1]), reverse=True)
        top_rows = indexed[: self.settings.sparse_retrieval_k]

        candidates: list[dict[str, Any]] = []
        for rank, (row_index, score) in enumerate(top_rows, start=1):
            row = rows[row_index]
            candidates.append(
                {
                    "chunk_id": str(row["chunk_id"]),
                    "doc_id": str(row["doc_id"]),
                    "page": int(row.get("page", 0)),
                    "text": str(row.get("text", "")),
                    "score": float(score),
                    "bm25_score": float(score),
                    "bm25_rank": rank,
                }
            )
        return candidates

    def _rrf_fuse(
        self,
        dense_candidates: list[dict[str, Any]],
        sparse_candidates: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        fused: dict[str, dict[str, Any]] = {}

        def add_candidates(candidates: list[dict[str, Any]], score_key: str) -> None:
            for rank, candidate in enumerate(candidates, start=1):
                chunk_id = str(candidate["chunk_id"])
                entry = fused.get(chunk_id)
                if entry is None:
                    entry = {
                        "chunk_id": chunk_id,
                        "doc_id": str(candidate.get("doc_id", "")),
                        "page": int(candidate.get("page", 0)),
                        "text": str(candidate.get("text", "")),
                        "dense_score": 0.0,
                        "bm25_score": 0.0,
                        "rrf_score": 0.0,
                    }
                    fused[chunk_id] = entry

                entry["rrf_score"] += 1.0 / (self.settings.rrf_k + rank)
                entry[score_key] = float(candidate.get("score", 0.0))

        add_candidates(dense_candidates, "dense_score")
        add_candidates(sparse_candidates, "bm25_score")

        fused_list = sorted(
            fused.values(),
            key=lambda item: float(item.get("rrf_score", 0.0)),
            reverse=True,
        )
        return fused_list[: self.settings.rrf_fused_top_n]

    def _fallback_rerank(self, query: str, candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
        reranked: list[dict[str, Any]] = []
        for candidate in candidates:
            lexical = self._token_overlap(query, candidate["text"])
            normalized_rrf = min(1.0, float(candidate.get("rrf_score", 0.0)) * self.settings.rrf_k)
            combined = 0.6 * normalized_rrf + 0.4 * lexical
            row = dict(candidate)
            row["rerank_score"] = combined
            row["score"] = combined
            reranked.append(row)
        reranked.sort(key=lambda item: float(item["score"]), reverse=True)
        return reranked[: self.settings.final_top_k]

    def _rerank(self, query: str, candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not candidates:
            return []
        if not self.settings.enable_qwen_rerank or self.reranker is None:
            return self._fallback_rerank(query, candidates)

        try:
            reranked = self.reranker.rerank(
                query=query,
                candidates=candidates,
                top_n=self.settings.final_top_k,
            )
        except Exception:  # noqa: BLE001
            return self._fallback_rerank(query, candidates)
        return reranked[: self.settings.final_top_k]

    def retrieve(self, query: str, doc_ids: list[str] | None = None) -> RetrievalOutput:
        """Run hybrid retrieval: dense + BM25 -> RRF -> qwen3 rerank."""
        with ThreadPoolExecutor(max_workers=2) as executor:
            dense_future = executor.submit(self._dense_retrieve, query, doc_ids)
            sparse_future = executor.submit(self._bm25_retrieve, query, doc_ids)
            dense_candidates = dense_future.result()
            sparse_candidates = sparse_future.result()

        fused_candidates = self._rrf_fuse(dense_candidates, sparse_candidates)
        reranked = self._rerank(query, fused_candidates)
        selected = [
            item
            for item in reranked
            if float(item.get("score", 0.0)) >= self.settings.min_similarity
        ][: self.settings.final_top_k]

        return RetrievalOutput(
            chunks=selected,
            dense_hits=len(dense_candidates),
            sparse_hits=len(sparse_candidates),
            fused_hits=len(fused_candidates),
            reranked_hits=len(selected),
            score_map={
                str(item["chunk_id"]): float(item.get("score", 0.0))
                for item in selected
            },
        )
