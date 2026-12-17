"""Lightweight RAG evaluation metrics: Recall@K, MRR, Context Hit Rate, Groundedness."""

from __future__ import annotations

import statistics
from dataclasses import dataclass
from typing import Any

from retrieval_service import tokenize

_STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
    "in", "on", "at", "to", "for", "of", "and", "or", "with", "by", "as",
    "this", "that", "it", "its", "from", "not", "can", "will", "into",
}


@dataclass
class EvalCase:
    """Single evaluation benchmark case."""

    question: str
    expected_pages: list[int] | None = None
    expected_keywords: list[str] | None = None
    expected_source: str | None = None


def compute_groundedness(answer: str, context_snippets: list[str]) -> float:
    """Measure fraction of meaningful answer tokens grounded in retrieved snippets."""
    ans_tokens = [t for t in tokenize(answer) if t not in _STOPWORDS and len(t) > 2]
    if not ans_tokens:
        return 0.0
    ctx_vocab = set()
    for snippet in context_snippets:
        ctx_vocab.update(tokenize(snippet))
    if not ctx_vocab:
        return 0.0
    grounded = sum(1 for t in ans_tokens if t in ctx_vocab)
    return round(grounded / len(ans_tokens), 4)


def evaluate_rag_cases(rag_service: Any, cases: list[EvalCase]) -> dict[str, Any]:
    """Run evaluation cases against RAGService and return aggregate + per-case metrics."""
    if not cases:
        return {"total_cases": 0, "results": [], "summary": {}}

    results: list[dict[str, Any]] = []
    recalls: list[float] = []
    mrrs: list[float] = []
    keyword_hits: list[float] = []
    grounded_scores: list[float] = []
    latencies_ms: list[float] = []

    for case in cases:
        response = rag_service.ask(case.question)
        sources = response.get("sources") or []
        answer = response.get("answer") or ""
        metrics = response.get("metrics") or {}
        latencies_ms.append(float(metrics.get("total_ms", 0.0)))

        # Retrieval Recall@K and MRR based on expected_pages (and optional expected_source)
        recall = 1.0
        mrr = 1.0
        if case.expected_pages:
            expected_set = set(case.expected_pages)
            first_match_rank: int | None = None
            matched = False
            for rank, src in enumerate(sources, start=1):
                page_ok = int(src.get("page", -1)) in expected_set
                source_ok = (
                    case.expected_source is None
                    or src.get("source") == case.expected_source
                )
                if page_ok and source_ok:
                    matched = True
                    if first_match_rank is None:
                        first_match_rank = rank
            recall = 1.0 if matched else 0.0
            mrr = round(1.0 / first_match_rank, 4) if first_match_rank else 0.0
        recalls.append(recall)
        mrrs.append(mrr)

        # Keyword hit rate in answer + retrieved snippets
        combined_text = (answer + " " + " ".join(s.get("snippet", "") for s in sources)).lower()
        kw_hit = 1.0
        if case.expected_keywords:
            hits = sum(1 for kw in case.expected_keywords if kw.lower() in combined_text)
            kw_hit = round(hits / len(case.expected_keywords), 4)
        keyword_hits.append(kw_hit)

        grounded = compute_groundedness(
            answer, [s.get("snippet", "") for s in sources]
        )
        grounded_scores.append(grounded)

        results.append(
            {
                "question": case.question,
                "recall_at_k": recall,
                "mrr": mrr,
                "keyword_hit_rate": kw_hit,
                "groundedness": grounded,
                "total_ms": metrics.get("total_ms", 0.0),
                "sources_count": len(sources),
            }
        )

    return {
        "total_cases": len(cases),
        "summary": {
            "avg_recall_at_k": round(statistics.mean(recalls), 4),
            "avg_mrr": round(statistics.mean(mrrs), 4),
            "avg_keyword_hit_rate": round(statistics.mean(keyword_hits), 4),
            "avg_groundedness": round(statistics.mean(grounded_scores), 4),
            "avg_latency_ms": round(statistics.mean(latencies_ms), 2),
        },
        "results": results,
    }
