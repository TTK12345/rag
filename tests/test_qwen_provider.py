"""Tests for Qwen provider configuration."""

from __future__ import annotations

from src.config.settings import Settings
from src.providers.qwen import build_embedding_model, build_reranker


def test_dashscope_embedding_uses_string_input_mode() -> None:
    settings = Settings(
        QWEN_API_KEY="dummy-key",
        QWEN_BASE_URL="https://dashscope.aliyuncs.com/compatible-mode/v1",
        QWEN_EMBEDDING_MODEL="text-embedding-v3",
    )

    model = build_embedding_model(settings)
    assert model.check_embedding_ctx_length is False
    assert model.chunk_size == 10


def test_dashscope_embedding_batch_size_is_capped() -> None:
    settings = Settings(
        QWEN_API_KEY="dummy-key",
        QWEN_BASE_URL="https://dashscope.aliyuncs.com/compatible-mode/v1",
        QWEN_EMBEDDING_MODEL="text-embedding-v3",
        EMBEDDING_BATCH_SIZE=64,
    )

    model = build_embedding_model(settings)
    assert model.chunk_size == 10


def test_dashscope_text_embedding_alias_is_mapped() -> None:
    settings = Settings(
        QWEN_API_KEY="dummy-key",
        QWEN_BASE_URL="https://dashscope.aliyuncs.com/compatible-mode/v1",
        QWEN_EMBEDDING_MODEL="text-embedding-3",
    )

    model = build_embedding_model(settings)
    assert model.model == "text-embedding-v3"


def test_non_dashscope_embedding_model_is_not_mapped() -> None:
    settings = Settings(
        QWEN_API_KEY="dummy-key",
        QWEN_BASE_URL="https://api.openai.com/v1",
        QWEN_EMBEDDING_MODEL="text-embedding-3",
    )

    model = build_embedding_model(settings)
    assert model.model == "text-embedding-3"


def test_build_reranker_uses_qwen3_model() -> None:
    settings = Settings(
        QWEN_API_KEY="dummy-key",
        QWEN_RERANK_MODEL="qwen3-rerank",
        FINAL_TOP_K=12,
    )
    reranker = build_reranker(settings)
    assert reranker.model == "qwen3-rerank"
    assert reranker.default_top_n == 12
