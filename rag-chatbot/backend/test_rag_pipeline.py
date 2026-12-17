"""Unit tests for LangGraph RAG pipeline, evaluation metrics, and streaming."""

from __future__ import annotations

import sys
import types
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

# Provide minimal stubs if heavy optional ML packages are not installed in CI
for mod_name in ("chromadb", "sentence_transformers", "langchain_ollama", "langchain_text_splitters", "pypdf"):
    if mod_name not in sys.modules:
        stub = types.ModuleType(mod_name)
        if mod_name == "chromadb":
            stub.PersistentClient = lambda *a, **kw: None
        elif mod_name == "sentence_transformers":
            stub.SentenceTransformer = lambda *a, **kw: None
        elif mod_name == "langchain_ollama":
            class _StubChatOllama:
                def __init__(self, *a, **kw):
                    pass
            stub.ChatOllama = _StubChatOllama
        elif mod_name == "langchain_text_splitters":
            class _StubSplitter:
                def __init__(self, *a, **kw):
                    pass
                def split_text(self, text):
                    return [text]
            stub.RecursiveCharacterTextSplitter = _StubSplitter
        elif mod_name == "pypdf":
            stub.PdfReader = lambda *a, **kw: None
            errors_mod = types.ModuleType("pypdf.errors")
            errors_mod.PdfReadError = Exception
            sys.modules["pypdf.errors"] = errors_mod
            stub.errors = errors_mod
        sys.modules[mod_name] = stub

if "langchain_core" not in sys.modules:
    lc_core = types.ModuleType("langchain_core")
    lc_msgs = types.ModuleType("langchain_core.messages")
    class _Msg:
        def __init__(self, content=""):
            self.content = content
    lc_msgs.AIMessage = _Msg
    lc_msgs.HumanMessage = _Msg
    lc_msgs.SystemMessage = _Msg
    sys.modules["langchain_core"] = lc_core
    sys.modules["langchain_core.messages"] = lc_msgs

from evaluator import EvalCase, compute_groundedness, evaluate_rag_cases
from retrieval_service import RetrievedChunk


class _FakeCollection:
    def count(self):
        return 1


class _FakeProviderManager:
    def get_active_credentials(self):
        return "api", "mock-model", object(), "sk-test-key"


class _FakeRAGService:
    def __init__(self) -> None:
        self.provider_manager = _FakeProviderManager()
        self.rewritten_calls = 0

    def _get_collection(self):
        return _FakeCollection()

    def _normalize_history(self, history):
        return history or []

    def rewrite_query_with_history(self, question, history, mode, active_model, spec, key):
        if history:
            self.rewritten_calls += 1
            return f"rewritten: {question}"
        return question

    def retrieve_chunks(self, query, doc_ids=None, top_k=4):
        return [
            RetrievedChunk(
                chunk_id="doc1_chunk_0",
                text="FastAPI uses Pydantic for request validation and Starlette for async HTTP.",
                metadata={"doc_id": "doc1", "source": "guide.pdf", "page": 3},
                vector_score=0.91,
                bm25_score=2.4,
                rrf_score=0.032,
                rerank_score=3.5,
            )
        ], 12.5

    def format_context_and_sources(self, chunks):
        return chunks[0].text, [
            {
                "source": "guide.pdf",
                "page": 3,
                "snippet": chunks[0].text,
                "rerank_score": 3.5,
            }
        ]

    def _build_llm_messages(self, question, context_text, history):
        return [], f"{context_text}\n{question}"


def test_rag_graph_runs_with_memory_and_returns_citations(monkeypatch):
    import rag_graph

    monkeypatch.setattr(
        rag_graph,
        "invoke_platform_chat",
        lambda *a, **kw: ("FastAPI uses Pydantic for request validation.", 18),
    )

    svc = _FakeRAGService()
    result = rag_graph.run_rag_graph(
        svc,
        question="What does it use for validation?",
        history=[{"role": "user", "content": "Tell me about FastAPI"}],
    )

    assert svc.rewritten_calls == 1
    assert result["rewritten_query"] == "rewritten: What does it use for validation?"
    assert "Pydantic" in result["answer"]
    assert result["sources"][0]["page"] == 3
    assert result["metrics"]["chunks_retrieved"] == 1


def test_evaluator_computes_recall_mrr_and_groundedness(monkeypatch):
    import rag_graph

    monkeypatch.setattr(
        rag_graph,
        "invoke_platform_chat",
        lambda *a, **kw: ("FastAPI uses Pydantic for request validation.", 18),
    )

    svc = _FakeRAGService()
    svc.ask = lambda q: rag_graph.run_rag_graph(svc, question=q, history=[])

    report = evaluate_rag_cases(
        svc,
        [
            EvalCase(
                question="How does FastAPI validate requests?",
                expected_pages=[3],
                expected_keywords=["Pydantic", "validation"],
                expected_source="guide.pdf",
            )
        ],
    )

    assert report["total_cases"] == 1
    assert report["summary"]["avg_recall_at_k"] == 1.0
    assert report["summary"]["avg_mrr"] == 1.0
    assert report["summary"]["avg_keyword_hit_rate"] == 1.0
    assert report["summary"]["avg_groundedness"] > 0.5


def test_compute_groundedness_handles_empty_inputs():
    assert compute_groundedness("", ["some context"]) == 0.0
    assert compute_groundedness("FastAPI validation", []) == 0.0
