"""LangGraph-powered RAG orchestration workflow (memory -> hybrid retrieve -> generate)."""

from __future__ import annotations

import time
from typing import Any, TypedDict

from langchain_ollama import ChatOllama

import config
from provider_service import ProviderError, invoke_platform_chat
from retrieval_service import RetrievedChunk

try:
    from langgraph.graph import END, StateGraph

    LANGGRAPH_AVAILABLE = True
except ImportError:  # pragma: no cover - fallback when langgraph is not installed
    END = "__end__"
    StateGraph = None
    LANGGRAPH_AVAILABLE = False


class RAGGraphState(TypedDict, total=False):
    """Typed state passed through the LangGraph RAG nodes."""

    question: str
    history: list[dict[str, str]]
    doc_ids: list[str] | None
    search_query: str
    mode: str
    active_model: str
    platform_spec: Any
    api_key: str | None
    chunks: list[RetrievedChunk]
    retrieval_ms: float
    llm_ms: float
    total_start: float
    answer: str
    sources: list[dict[str, Any]]
    eval_count: int | None
    tokens_per_sec: float | None


def run_rag_graph(
    rag_service: Any,
    *,
    question: str,
    history: list[dict[str, str]],
    doc_ids: list[str] | None = None,
) -> dict[str, Any]:
    """Execute the stateful RAG workflow via LangGraph (or equivalent sequential runner)."""
    from rag_service import (
        NoDocumentIndexedError,
        OllamaUnavailableError,
        RAGServiceError,
    )

    cleaned_question = question.strip()
    if not cleaned_question:
        raise RAGServiceError("Please enter a non-empty question.")

    collection = rag_service._get_collection()
    if collection.count() == 0:
        raise NoDocumentIndexedError(
            "No PDF document is indexed yet. Please upload a PDF first."
        )

    mode, active_model, platform_spec, api_key = (
        rag_service.provider_manager.get_active_credentials()
    )
    if mode == "ollama":
        ollama_status = rag_service.check_ollama(active_model)
        if not ollama_status["connected"] or not ollama_status["model_available"]:
            raise OllamaUnavailableError(ollama_status["error"])

    def rewrite_query_node(state: RAGGraphState) -> RAGGraphState:
        rewritten = rag_service.rewrite_query_with_history(
            state["question"],
            state.get("history", []),
            state["mode"],
            state["active_model"],
            state.get("platform_spec"),
            state.get("api_key"),
        )
        return {"search_query": rewritten}

    def hybrid_retrieve_node(state: RAGGraphState) -> RAGGraphState:
        chunks, retrieval_ms = rag_service.retrieve_chunks(
            state["search_query"],
            doc_ids=state.get("doc_ids"),
        )
        return {"chunks": chunks, "retrieval_ms": retrieval_ms}

    def route_after_retrieval(state: RAGGraphState) -> str:
        return "generate_answer" if state.get("chunks") else "no_context_fallback"

    def no_context_fallback_node(state: RAGGraphState) -> RAGGraphState:
        return {
            "answer": "I could not find the answer to this question in the uploaded document.",
            "sources": [],
            "llm_ms": 0.0,
            "eval_count": None,
            "tokens_per_sec": None,
        }

    def generate_answer_node(state: RAGGraphState) -> RAGGraphState:
        chunks = state["chunks"]
        context_text, sources = rag_service.format_context_and_sources(chunks)
        messages, user_prompt = rag_service._build_llm_messages(
            state["question"], context_text, state.get("history", [])
        )

        llm_start = time.perf_counter()
        eval_count: int | None = None
        tokens_per_sec: float | None = None

        if (
            state["mode"] == "api"
            and state.get("platform_spec") is not None
            and state.get("api_key") is not None
        ):
            try:
                answer_text, eval_count = invoke_platform_chat(
                    state["platform_spec"],
                    state["api_key"],
                    state["active_model"],
                    config.RAG_SYSTEM_PROMPT,
                    user_prompt,
                    temperature=config.LLM_TEMPERATURE,
                )
            except ProviderError as exc:
                raise RAGServiceError(str(exc)) from exc
            llm_ms = round((time.perf_counter() - llm_start) * 1000, 1)
            if isinstance(eval_count, int) and llm_ms > 0:
                tokens_per_sec = round(eval_count / (llm_ms / 1000.0), 1)
        else:
            llm = ChatOllama(
                model=state["active_model"],
                base_url=config.OLLAMA_BASE_URL,
                temperature=config.LLM_TEMPERATURE,
                num_ctx=config.OLLAMA_NUM_CTX,
            )
            try:
                ai_message = llm.invoke(messages)
                answer_text = str(ai_message.content).strip()
            except Exception as exc:
                raise OllamaUnavailableError(
                    f"Failed to generate answer with Ollama ({state['active_model']}): {exc}"
                ) from exc

            llm_ms = round((time.perf_counter() - llm_start) * 1000, 1)
            meta = getattr(ai_message, "response_metadata", {}) or {}
            eval_count = meta.get("eval_count")
            eval_duration_ns = meta.get("eval_duration")
            if (
                isinstance(eval_count, int)
                and isinstance(eval_duration_ns, int)
                and eval_duration_ns > 0
            ):
                tokens_per_sec = round(eval_count / (eval_duration_ns / 1e9), 1)

        return {
            "answer": answer_text,
            "sources": sources,
            "llm_ms": llm_ms,
            "eval_count": eval_count,
            "tokens_per_sec": tokens_per_sec,
        }

    initial_state: RAGGraphState = {
        "question": cleaned_question,
        "history": history,
        "doc_ids": doc_ids,
        "mode": mode,
        "active_model": active_model,
        "platform_spec": platform_spec,
        "api_key": api_key,
        "total_start": time.perf_counter(),
    }

    if LANGGRAPH_AVAILABLE and StateGraph is not None:
        graph = StateGraph(RAGGraphState)
        graph.add_node("rewrite_query", rewrite_query_node)
        graph.add_node("hybrid_retrieve", hybrid_retrieve_node)
        graph.add_node("generate_answer", generate_answer_node)
        graph.add_node("no_context_fallback", no_context_fallback_node)

        graph.set_entry_point("rewrite_query")
        graph.add_edge("rewrite_query", "hybrid_retrieve")
        graph.add_conditional_edges(
            "hybrid_retrieve",
            route_after_retrieval,
            {
                "generate_answer": "generate_answer",
                "no_context_fallback": "no_context_fallback",
            },
        )
        graph.add_edge("generate_answer", END)
        graph.add_edge("no_context_fallback", END)

        final_state = graph.compile().invoke(initial_state)
    else:
        state = dict(initial_state)
        state.update(rewrite_query_node(state))
        state.update(hybrid_retrieve_node(state))
        branch = route_after_retrieval(state)
        if branch == "generate_answer":
            state.update(generate_answer_node(state))
        else:
            state.update(no_context_fallback_node(state))
        final_state = state

    total_ms = round((time.perf_counter() - initial_state["total_start"]) * 1000, 1)
    chunks = final_state.get("chunks") or []
    return {
        "answer": final_state["answer"],
        "sources": final_state.get("sources") or [],
        "rewritten_query": final_state.get("search_query", cleaned_question),
        "metrics": {
            "total_ms": total_ms,
            "total_sec": round(total_ms / 1000, 2),
            "retrieval_ms": final_state.get("retrieval_ms", 0.0),
            "llm_ms": final_state.get("llm_ms", 0.0),
            "chunks_retrieved": len(chunks),
            "tokens": final_state.get("eval_count"),
            "tokens_per_sec": final_state.get("tokens_per_sec"),
        },
    }
