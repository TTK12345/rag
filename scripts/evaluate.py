"""Evaluate retrieval/citation metrics against a QA dataset."""

from __future__ import annotations

import argparse
import json
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from src.config.settings import get_settings
from src.eval.metrics import (
    citation_hit_rate,
    mean_reciprocal_rank,
    no_answer_precision,
    recall_at_k,
)


def _post_json(url: str, payload: dict[str, Any]) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url=url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request) as response:
        return json.loads(response.read().decode("utf-8"))


def run_eval(dataset_path: Path, api_base: str) -> dict[str, float]:
    samples = json.loads(dataset_path.read_text(encoding="utf-8"))
    if not isinstance(samples, list):
        raise ValueError("Dataset must be a JSON array.")

    retrieved_ids: list[list[str]] = []
    citation_ids: list[list[str]] = []
    relevant_ids: list[set[str]] = []
    predicted_answers: list[str] = []
    expected_no_answer: list[bool] = []

    for sample in samples:
        payload = {
            "question": sample["question"],
            "doc_ids": sample.get("doc_ids"),
            "return_debug": True,
        }
        result = _post_json(f"{api_base.rstrip('/')}/qa", payload)

        debug = result.get("debug") or {}
        retrieved_ids.append(list(debug.get("selected_chunk_ids") or []))
        citation_ids.append([citation["chunk_id"] for citation in result.get("citations", [])])
        relevant_ids.append(set(sample.get("relevant_chunk_ids", [])))
        predicted_answers.append(result.get("answer", ""))
        expected_no_answer.append(bool(sample.get("expected_no_answer", False)))

    settings = get_settings()
    return {
        "recall_at_5": recall_at_k(retrieved_ids, relevant_ids, k=5),
        "recall_at_8": recall_at_k(retrieved_ids, relevant_ids, k=8),
        "mrr": mean_reciprocal_rank(retrieved_ids, relevant_ids),
        "citation_hit_rate": citation_hit_rate(citation_ids, relevant_ids),
        "no_answer_precision": no_answer_precision(
            predicted_answers,
            expected_no_answer,
            settings.no_answer_text,
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate QA quality metrics.")
    parser.add_argument("--dataset", required=True, help="Path to JSON dataset file.")
    parser.add_argument("--api-base", default="http://127.0.0.1:8000", help="API base URL.")
    args = parser.parse_args()

    dataset_path = Path(args.dataset)
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")

    try:
        metrics = run_eval(dataset_path=dataset_path, api_base=args.api_base)
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Cannot reach API at {args.api_base}: {exc}") from exc

    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
