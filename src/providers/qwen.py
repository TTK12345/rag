"""Qwen model factories via DashScope-compatible OpenAI API."""

from __future__ import annotations

from http import HTTPStatus
from typing import Any

from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from src.config.settings import Settings


def _validate_api_key(settings: Settings) -> None:
    if not settings.qwen_api_key:
        raise ValueError("QWEN_API_KEY is required to call Qwen models.")


def build_chat_model(settings: Settings) -> ChatOpenAI:
    """Build chat model client for answer generation and query rewrite."""
    _validate_api_key(settings)
    return ChatOpenAI(
        model=settings.qwen_llm_model,
        api_key=settings.qwen_api_key,
        base_url=settings.qwen_base_url,
        temperature=0.1,
    )


def _resolve_embedding_model(settings: Settings) -> str:
    """Resolve provider-specific embedding model aliases."""
    model = settings.qwen_embedding_model.strip()
    base_url = settings.qwen_base_url.lower().strip()

    # DashScope does not expose OpenAI's text-embedding-3 names directly.
    # Map common aliases to a supported DashScope embedding model.
    if "dashscope.aliyuncs.com" in base_url and model in {
        "text-embedding-3",
        "text-embedding-3-small",
        "text-embedding-3-large",
    }:
        return "text-embedding-v3"
    return model


def build_embedding_model(settings: Settings) -> OpenAIEmbeddings:
    """Build embedding model client for vector indexing and retrieval."""
    _validate_api_key(settings)
    batch_size = max(1, min(settings.embedding_batch_size, 10))
    resolved_model = _resolve_embedding_model(settings)
    return OpenAIEmbeddings(
        model=resolved_model,
        api_key=settings.qwen_api_key,
        base_url=settings.qwen_base_url,
        # DashScope-compatible embedding endpoints expect input as string/list[str].
        # Disabling length-safe preprocessing avoids sending token-id arrays.
        check_embedding_ctx_length=False,
        # DashScope embedding API enforces a max input batch size of 10.
        chunk_size=batch_size,
    )


class QwenTextReranker:
    """Rerank candidate chunks with DashScope TextReRank."""

    def __init__(self, api_key: str, model: str, default_top_n: int) -> None:
        self.api_key = api_key
        self.model = model
        self.default_top_n = default_top_n

    @staticmethod
    def _result_value(result: Any, key: str, default: Any = None) -> Any:
        if isinstance(result, dict):
            return result.get(key, default)
        return getattr(result, key, default)

    def rerank(
        self,
        query: str,
        candidates: list[dict[str, Any]],
        top_n: int | None = None,
    ) -> list[dict[str, Any]]:
        """Return reranked candidates with qwen3-rerank relevance scores."""
        if not candidates:
            return []

        try:
            from dashscope import TextReRank
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError(
                "dashscope is required for qwen3-rerank. Install with `pip install dashscope`."
            ) from exc

        target_top_n = max(1, min(top_n or self.default_top_n, len(candidates)))
        documents = [str(candidate.get("text", "")) for candidate in candidates]

        response = TextReRank.call(
            model=self.model,
            query=query,
            documents=documents,
            return_documents=False,
            top_n=target_top_n,
            api_key=self.api_key,
        )

        if getattr(response, "status_code", None) != HTTPStatus.OK:
            code = getattr(response, "code", "unknown_error")
            message = getattr(response, "message", "rerank request failed")
            raise RuntimeError(f"Qwen reranker failed: {code} - {message}")

        output = getattr(response, "output", None)
        results = getattr(output, "results", None)
        if results is None and isinstance(output, dict):
            results = output.get("results")
        if not results:
            raise RuntimeError("Qwen reranker returned no results.")

        reranked: list[dict[str, Any]] = []
        for rank, result in enumerate(results, start=1):
            index = int(self._result_value(result, "index", -1))
            if index < 0 or index >= len(candidates):
                continue
            relevance_score = float(self._result_value(result, "relevance_score", 0.0))
            candidate = dict(candidates[index])
            candidate["score"] = relevance_score
            candidate["rerank_score"] = relevance_score
            candidate["rerank_rank"] = rank
            reranked.append(candidate)

        if not reranked:
            raise RuntimeError("Qwen reranker produced invalid candidate indices.")
        return reranked


def build_reranker(settings: Settings) -> QwenTextReranker:
    """Build qwen3-rerank client for post-retrieval reranking."""
    _validate_api_key(settings)
    return QwenTextReranker(
        api_key=settings.qwen_api_key,
        model=settings.qwen_rerank_model,
        default_top_n=settings.final_top_k,
    )
