"""Service layer: validated batch evaluation over the retrieval core."""
from __future__ import annotations
from dataclasses import asdict
from typing import Any
from .core import Retriever, grounding_score, precision_at_k, recall_at_k
from .logging_config import get_logger

logger = get_logger(__name__)

class ValidationError(ValueError):
    """Raised when a request payload fails validation."""

def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValidationError(message)

def evaluate_dataset(documents: dict[str, str], cases: list[dict[str, Any]], top_k: int = 3) -> dict[str, Any]:
    """Run labelled evaluation cases and return per-case + aggregate metrics."""
    _require(isinstance(documents, dict) and bool(documents), "documents must be a non-empty object")
    _require(all(isinstance(k, str) and isinstance(v, str) and v.strip() for k, v in documents.items()),
             "document ids and texts must be non-empty strings")
    _require(isinstance(cases, list) and bool(cases), "cases must be a non-empty array")
    _require(isinstance(top_k, int) and not isinstance(top_k, bool) and 1 <= top_k <= 50,
             "top_k must be an integer between 1 and 50")
    retriever = Retriever(documents)
    results, precisions, recalls, groundings = [], [], [], []
    for index, case in enumerate(cases):
        _require(isinstance(case, dict), f"cases[{index}] must be an object")
        query = case.get("query")
        relevant = case.get("relevant", [])
        _require(isinstance(query, str) and bool(query.strip()), f"cases[{index}].query is required")
        _require(isinstance(relevant, list) and all(isinstance(r, str) for r in relevant),
                 f"cases[{index}].relevant must be an array of strings")
        passages = retriever.search(query, top_k=top_k)
        retrieved = [p.id for p in passages]
        precision = precision_at_k(retrieved, set(relevant), top_k)
        recall = recall_at_k(retrieved, set(relevant), top_k)
        precisions.append(precision); recalls.append(recall)
        entry: dict[str, Any] = {"query": query, "retrieved": [asdict(p) for p in passages],
                                 "precision_at_k": round(precision, 4), "recall_at_k": round(recall, 4)}
        answer = case.get("answer")
        if answer is not None:
            _require(isinstance(answer, str), f"cases[{index}].answer must be a string")
            context = " ".join(p.text for p in passages)
            score = grounding_score(answer, context)
            groundings.append(score)
            entry["grounding_score"] = round(score, 4)
        results.append(entry)
    report = {
        "cases": len(cases), "top_k": top_k, "documents": len(documents),
        "mean_precision_at_k": round(sum(precisions) / len(precisions), 4),
        "mean_recall_at_k": round(sum(recalls) / len(recalls), 4),
        "mean_grounding_score": round(sum(groundings) / len(groundings), 4) if groundings else None,
        "results": results,
    }
    logger.info("evaluation_complete", extra={"cases": len(cases), "documents": len(documents)})
    return report

def run_payload(payload: dict[str, Any]) -> dict[str, Any]:
    _require(isinstance(payload, dict), "payload must be a JSON object")
    return evaluate_dataset(payload.get("documents", {}), payload.get("cases", []),
                            int(payload.get("top_k", 3)))
