"""Tests for retrieval evaluation metrics."""

from __future__ import annotations

from src.eval.metrics import (
    citation_hit_rate,
    mean_reciprocal_rank,
    no_answer_precision,
    recall_at_k,
)


def test_recall_and_mrr() -> None:
    retrieved = [["c1", "c2", "c3"], ["c7", "c8"]]
    relevant = [{"c2"}, {"c8", "c9"}]

    assert recall_at_k(retrieved, relevant, k=2) == 0.75
    assert mean_reciprocal_rank(retrieved, relevant) == 0.5


def test_citation_hit_rate() -> None:
    predicted = [["c2", "c5"], ["c8"]]
    relevant = [{"c2"}, {"c8", "c9"}]
    assert citation_hit_rate(predicted, relevant) == 0.75


def test_no_answer_precision() -> None:
    no_answer = "insufficient evidence"
    predictions = [no_answer, "some answer", no_answer]
    expected = [True, False, False]

    assert no_answer_precision(predictions, expected, no_answer_text=no_answer) == 0.5
