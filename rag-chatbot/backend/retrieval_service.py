"""Hybrid retrieval (Dense Vector + BM25 + RRF) and reranking service."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any

import config

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenizer for BM25 and lexical overlap."""
    return _TOKEN_RE.findall(text.lower())


@dataclass
class RetrievedChunk:
    """Single retrieved chunk with hybrid and rerank scoring metadata."""

    chunk_id: str
    text: str
    metadata: dict[str, Any]
    vector_score: float = 0.0
    bm25_score: float = 0.0
    rrf_score: float = 0.0
    rerank_score: float = 0.0


class BM25Index:
    """Lightweight, zero-dependency BM25Okapi scorer over a list of chunks."""

    def __init__(
        self,
        chunk_ids: list[str],
        documents: list[str],
        metadatas: list[dict[str, Any]],
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self.chunk_ids = chunk_ids
        self.documents = documents
        self.metadatas = metadatas
        self.k1 = k1
        self.b = b
        self._doc_freqs: list[Counter[str]] = []
        self._doc_lens: list[int] = []
        self._idf: dict[str, float] = {}
        self._avgdl = 0.0
        self._build()

    def _build(self) -> None:
        n_docs = len(self.documents)
        if n_docs == 0:
            return
        df: Counter[str] = Counter()
        total_len = 0
        for doc in self.documents:
            tokens = tokenize(doc)
            tf = Counter(tokens)
            self._doc_freqs.append(tf)
            self._doc_lens.append(len(tokens))
            total_len += len(tokens)
            for term in tf:
                df[term] += 1
        self._avgdl = total_len / n_docs if n_docs else 1.0
        for term, freq in df.items():
            self._idf[term] = math.log((n_docs - freq + 0.5) / (freq + 0.5) + 1.0)

    def score_query(self, query: str) -> list[tuple[int, float]]:
        """Return (doc_index, bm25_score) pairs sorted descending."""
        q_tokens = tokenize(query)
        if not q_tokens or not self.documents:
            return []

        scores: list[tuple[int, float]] = []
        avgdl = self._avgdl or 1.0
        for idx, tf in enumerate(self._doc_freqs):
            doc_len = self._doc_lens[idx]
            score = 0.0
            for term in q_tokens:
                if term not in tf:
                    continue
                idf = self._idf.get(term, 0.0)
                freq = tf[term]
                denom = freq + self.k1 * (1.0 - self.b + self.b * (doc_len / avgdl))
                score += idf * (freq * (self.k1 + 1.0)) / denom
            if score > 0.0:
                scores.append((idx, score))

        scores.sort(key=lambda item: item[1], reverse=True)
        return scores


class HybridRetriever:
    """Combines ChromaDB dense vector search with BM25 via Reciprocal Rank Fusion + Reranking."""

    def __init__(self, cross_encoder: Any = None) -> None:
        self._cross_encoder = cross_encoder
        self._cross_encoder_load_attempted = False

    def _get_cross_encoder(self) -> Any:
        if not config.ENABLE_CROSS_ENCODER_RERANKER:
            return None
        if self._cross_encoder is not None:
            return self._cross_encoder
        if self._cross_encoder_load_attempted:
            return None
        self._cross_encoder_load_attempted = True
        try:
            from sentence_transformers import CrossEncoder

            self._cross_encoder = CrossEncoder(
                config.CROSS_ENCODER_MODEL_NAME,
                device=config.EMBEDDING_DEVICE,
            )
        except Exception:
            self._cross_encoder = None
        return self._cross_encoder

    def retrieve(
        self,
        collection: Any,
        query_embedding: list[list[float]],
        query_text: str,
        top_k: int = config.TOP_K,
        candidates_k: int = config.HYBRID_CANDIDATES_K,
        doc_ids: list[str] | None = None,
    ) -> list[RetrievedChunk]:
        """Run dense vector + BM25 search, fuse with RRF, and rerank."""
        where_filter = {"doc_id": {"$in": doc_ids}} if doc_ids else None
        all_data = collection.get(
            where=where_filter,
            include=["documents", "metadatas"],
        )
        all_ids: list[str] = all_data.get("ids") or []
        all_docs: list[str] = all_data.get("documents") or []
        all_metas: list[dict[str, Any]] = all_data.get("metadatas") or []

        if not all_ids:
            return []

        n_results = min(candidates_k, len(all_ids))
        vec_results = collection.query(
            query_embeddings=query_embedding,
            n_results=n_results,
            where=where_filter,
            include=["documents", "metadatas", "distances"],
        )
        vec_ids = (vec_results.get("ids") or [[]])[0]
        vec_docs = (vec_results.get("documents") or [[]])[0]
        vec_metas = (vec_results.get("metadatas") or [[]])[0]
        vec_dists = (vec_results.get("distances") or [[]])[0]

        chunks_by_id: dict[str, RetrievedChunk] = {}
        for rank, (cid, doc, meta, dist) in enumerate(
            zip(vec_ids, vec_docs, vec_metas, vec_dists), start=1
        ):
            sim = max(0.0, 1.0 - float(dist))
            chunks_by_id[cid] = RetrievedChunk(
                chunk_id=cid,
                text=doc,
                metadata=meta or {},
                vector_score=round(sim, 4),
                rrf_score=1.0 / (config.RRF_K + rank),
            )

        bm25 = BM25Index(all_ids, all_docs, all_metas)
        bm25_hits = bm25.score_query(query_text)[:n_results]
        for rank, (idx, bscore) in enumerate(bm25_hits, start=1):
            cid = all_ids[idx]
            if cid not in chunks_by_id:
                chunks_by_id[cid] = RetrievedChunk(
                    chunk_id=cid,
                    text=all_docs[idx],
                    metadata=all_metas[idx] or {},
                )
            chunks_by_id[cid].bm25_score = round(bscore, 4)
            chunks_by_id[cid].rrf_score += 1.0 / (config.RRF_K + rank)

        candidates = list(chunks_by_id.values())
        candidates.sort(key=lambda c: c.rrf_score, reverse=True)
        candidates = candidates[:candidates_k]

        return self.rerank(query_text, candidates, top_k=top_k)

    def rerank(
        self,
        query_text: str,
        candidates: list[RetrievedChunk],
        top_k: int = config.TOP_K,
    ) -> list[RetrievedChunk]:
        """Rerank fused candidates using CrossEncoder if enabled, else RRF + lexical coverage."""
        if not candidates:
            return []

        cross_encoder = self._get_cross_encoder()
        if cross_encoder is not None:
            pairs = [(query_text, c.text) for c in candidates]
            scores = cross_encoder.predict(pairs)
            for chunk, score in zip(candidates, scores):
                chunk.rerank_score = round(float(score), 4)
            candidates.sort(key=lambda c: c.rerank_score, reverse=True)
            return candidates[:top_k]

        q_terms = set(tokenize(query_text))
        for chunk in candidates:
            if q_terms:
                doc_terms = set(tokenize(chunk.text))
                coverage = len(q_terms & doc_terms) / len(q_terms)
            else:
                coverage = 0.0
            chunk.rerank_score = round(chunk.rrf_score * 100.0 + coverage * 0.5, 4)

        candidates.sort(key=lambda c: c.rerank_score, reverse=True)
        return candidates[:top_k]
