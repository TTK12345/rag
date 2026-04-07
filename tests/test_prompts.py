"""Tests for RAG prompt helpers."""

from __future__ import annotations

from src.prompts.rag_prompts import ANSWER_PROMPT, build_context_block


def test_build_context_block_handles_missing_metadata() -> None:
    chunks = [
        {"chunk_id": "c1", "doc_id": "d1", "text": "hello"},
        {"text": "world"},
    ]
    context = build_context_block(chunks)
    assert "[d1:p0:c1] hello" in context
    assert "[unknown_doc:p0:unknown_chunk] world" in context


def test_answer_prompt_formats_without_page_keyerror() -> None:
    rendered = ANSWER_PROMPT.format(
        question="What is this document about?",
        no_answer_text="No evidence.",
        context="[d1:p1:c1] sample",
    )
    assert "[doc_id:p{page}:chunk_id]" in rendered
