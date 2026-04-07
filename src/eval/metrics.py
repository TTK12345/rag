"""Evaluation metrics for retrieval quality and grounding behavior."""

from __future__ import annotations

from typing import Sequence


def recall_at_k(
    retrieved_chunk_ids: Sequence[Sequence[str]],
    relevant_chunk_ids: Sequence[set[str]],
    k: int,
) -> float:
    """Compute average recall@k across samples."""
    if not retrieved_chunk_ids:
        return 0.0

    recalls: list[float] = []
    for retrieved, relevant in zip(retrieved_chunk_ids, relevant_chunk_ids, strict=False):
        if not relevant:
            recalls.append(1.0)
            continue
        top_k = list(retrieved)[:k]
        hits = len([chunk_id for chunk_id in top_k if chunk_id in relevant])
        recalls.append(hits / len(relevant))
    return sum(recalls) / len(recalls)


def mean_reciprocal_rank(
    retrieved_chunk_ids: Sequence[Sequence[str]],
    relevant_chunk_ids: Sequence[set[str]],
) -> float:
    """Compute mean reciprocal rank for first relevant hit."""
    if not retrieved_chunk_ids:
        return 0.0

    reciprocal_ranks: list[float] = []
    for retrieved, relevant in zip(retrieved_chunk_ids, relevant_chunk_ids, strict=False):
        rank = 0.0
        for index, chunk_id in enumerate(retrieved, start=1):
            if chunk_id in relevant:
                rank = 1.0 / index
                break
        reciprocal_ranks.append(rank)
    return sum(reciprocal_ranks) / len(reciprocal_ranks)


def citation_hit_rate(
    predicted_citation_ids: Sequence[Sequence[str]],
    relevant_chunk_ids: Sequence[set[str]],
) -> float:
    """Compute average citation precision against relevant chunk sets."""
    if not predicted_citation_ids:
        return 0.0

    scores: list[float] = []
    for predicted, relevant in zip(predicted_citation_ids, relevant_chunk_ids, strict=False):
        if not predicted:
            scores.append(0.0)
            continue
        hits = len([chunk_id for chunk_id in predicted if chunk_id in relevant])
        scores.append(hits / len(predicted))
    return sum(scores) / len(scores)


def no_answer_precision(
    predicted_answers: Sequence[str],
    expected_no_answer: Sequence[bool],
    no_answer_text: str,
) -> float:
    """Precision for no-answer decisions."""
    predicted_flags = [answer.strip() == no_answer_text.strip() for answer in predicted_answers]

    true_positive = 0
    false_positive = 0
    for predicted, expected in zip(predicted_flags, expected_no_answer, strict=False):
        if predicted and expected:
            true_positive += 1
        elif predicted and not expected:
            false_positive += 1

    denominator = true_positive + false_positive
    if denominator == 0:
        return 0.0
    return true_positive / denominator
