"""Unit tests for hybrid retrieval (Dense + BM25 + RRF) and reranking."""

from __future__ import annotations

import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from retrieval_service import BM25Index, HybridRetriever, RetrievedChunk


class _FakeCollection:
    """Minimal Chroma collection stub for deterministic unit testing."""

    def __init__(self, items: list[dict]) -> None:
        self.items = items

    def _filtered(self, where: dict | None) -> list[dict]:
        if not where:
            return self.items
        allowed = set(where.get("doc_id", {}).get("$in", []))
        return [it for it in self.items if it["metadata"].get("doc_id") in allowed]

    def get(self, where: dict | None = None, include: list[str] | None = None) -> dict:
        rows = self._filtered(where)
        return {
            "ids": [r["id"] for r in rows],
            "documents": [r["document"] for r in rows],
            "metadatas": [r["metadata"] for r in rows],
        }

    def query(
        self,
        query_embeddings: list[list[float]],
        n_results: int,
        where: dict | None = None,
        include: list[str] | None = None,
    ) -> dict:
        rows = self._filtered(where)[:n_results]
        return {
            "ids": [[r["id"] for r in rows]],
            "documents": [[r["document"] for r in rows]],
            "metadatas": [[r["metadata"] for r in rows]],
            "distances": [[r.get("distance", 0.25) for r in rows]],
        }


def test_bm25_ranks_exact_keyword_match_first():
    index = BM25Index(
        chunk_ids=["c1", "c2", "c3"],
        documents=[
            "General overview of machine learning systems.",
            "ChromaDB stores dense embeddings and metadata locally.",
            "The error code ERR-9042 indicates a timeout during TLS handshake.",
        ],
        metadatas=[{"page": 1}, {"page": 2}, {"page": 3}],
    )
    hits = index.score_query("What does ERR-9042 mean?")
    assert hits
    top_idx, top_score = hits[0]
    assert top_idx == 2
    assert top_score > 0


def test_hybrid_retriever_fuses_dense_and_bm25_and_filters_doc_ids():
    collection = _FakeCollection(
        [
            {
                "id": "d1_c1",
                "document": "Warranty is valid for 12 months from purchase.",
                "metadata": {"doc_id": "doc1", "source": "a.pdf", "page": 1},
                "distance": 0.15,
            },
            {
                "id": "d2_c1",
                "document": "Kubernetes pod scheduling uses resource requests.",
                "metadata": {"doc_id": "doc2", "source": "b.pdf", "page": 4},
                "distance": 0.35,
            },
            {
                "id": "d2_c2",
                "document": "The special token XYZZY-77 unlocks maintenance mode.",
                "metadata": {"doc_id": "doc2", "source": "b.pdf", "page": 9},
                "distance": 0.60,
            },
        ]
    )

    retriever = HybridRetriever()
    results = retriever.retrieve(
        collection,
        query_embedding=[[0.1, 0.2]],
        query_text="XYZZY-77 maintenance mode",
        top_k=2,
        candidates_k=3,
        doc_ids=["doc2"],
    )

    assert len(results) == 2
    assert all(r.metadata["doc_id"] == "doc2" for r in results)
    assert results[0].chunk_id == "d2_c2"
    assert results[0].bm25_score > 0
    assert results[0].rerank_score > 0


def test_rerank_orders_by_cross_encoder_when_provided():
    class _FakeCrossEncoder:
        def predict(self, pairs):
            return [0.1 if "weak" in doc else 0.95 for _, doc in pairs]

    retriever = HybridRetriever(cross_encoder=_FakeCrossEncoder())
    candidates = [
        RetrievedChunk(chunk_id="1", text="weak match", metadata={"page": 1}, rrf_score=0.5),
        RetrievedChunk(chunk_id="2", text="strong match", metadata={"page": 2}, rrf_score=0.2),
    ]
    # Force cross-encoder path regardless of config toggle
    import config

    prev = config.ENABLE_CROSS_ENCODER_RERANKER
    config.ENABLE_CROSS_ENCODER_RERANKER = True
    try:
        ranked = retriever.rerank("query", candidates, top_k=2)
    finally:
        config.ENABLE_CROSS_ENCODER_RERANKER = prev

    assert ranked[0].chunk_id == "2"
    assert ranked[0].rerank_score == 0.95
