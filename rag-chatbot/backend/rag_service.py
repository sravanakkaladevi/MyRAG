"""Core RAG service: multi-PDF indexing, hybrid retrieval, reranking, memory, and Q&A."""

import hashlib
import json
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from typing import Any, Iterator

import chromadb
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_ollama import ChatOllama
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer

import config
from pdf_processor import PDFProcessingError, extract_pdf_pages
from provider_service import (
    ProviderError,
    ProviderManager,
    invoke_platform_chat,
)
from retrieval_service import HybridRetriever, RetrievedChunk


class RAGServiceError(Exception):
    """Base error for RAG pipeline failures."""


class OllamaUnavailableError(RAGServiceError):
    """Raised when Ollama is unreachable or the configured model is missing."""


class NoDocumentIndexedError(RAGServiceError):
    """Raised when chat is attempted before any PDF is indexed."""


class RAGService:
    """Manages multi-PDF ingestion, hybrid retrieval, reranking, memory, and Q&A."""

    def __init__(
        self,
        provider_manager: ProviderManager | None = None,
        retriever: HybridRetriever | None = None,
    ) -> None:
        self._embedder: SentenceTransformer | None = None
        self._chroma_client = chromadb.PersistentClient(
            path=str(config.CHROMA_PERSIST_DIR)
        )
        self._text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=config.CHUNK_SIZE,
            chunk_overlap=config.CHUNK_OVERLAP,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        self.provider_manager = provider_manager or ProviderManager()
        self.retriever = retriever or HybridRetriever()

    def _get_embedder(self) -> SentenceTransformer:
        if self._embedder is None:
            self._embedder = SentenceTransformer(
                config.EMBEDDING_MODEL_NAME,
                device=config.EMBEDDING_DEVICE,
            )
        return self._embedder

    def _get_collection(self):
        return self._chroma_client.get_or_create_collection(
            name=config.CHROMA_COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )

    def _read_docs_registry(self) -> dict[str, dict[str, Any]]:
        if config.INDEXED_DOCS_FILE.exists():
            try:
                data = json.loads(config.INDEXED_DOCS_FILE.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return data
            except json.JSONDecodeError:
                pass
        # Migrate legacy single-doc state if present
        if config.INDEX_STATE_FILE.exists():
            try:
                legacy = json.loads(config.INDEX_STATE_FILE.read_text(encoding="utf-8"))
                if isinstance(legacy, dict) and legacy.get("filename"):
                    doc_id = legacy.get("doc_id") or "legacy_doc"
                    legacy["doc_id"] = doc_id
                    return {doc_id: legacy}
            except json.JSONDecodeError:
                pass
        return {}

    def _write_docs_registry(self, registry: dict[str, dict[str, Any]]) -> None:
        if not registry:
            if config.INDEXED_DOCS_FILE.exists():
                config.INDEXED_DOCS_FILE.unlink()
            if config.INDEX_STATE_FILE.exists():
                config.INDEX_STATE_FILE.unlink()
            return
        config.INDEXED_DOCS_FILE.write_text(
            json.dumps(registry, indent=2),
            encoding="utf-8",
        )
        # Keep legacy single-doc summary updated for backward compatibility
        docs = list(registry.values())
        summary = {
            "filename": docs[0]["filename"] if len(docs) == 1 else f"{len(docs)} PDFs indexed",
            "total_pages": sum(int(d.get("total_pages", 0)) for d in docs),
            "chunks": sum(int(d.get("chunks", 0)) for d in docs),
            "documents": docs,
        }
        config.INDEX_STATE_FILE.write_text(
            json.dumps(summary, indent=2),
            encoding="utf-8",
        )

    def list_documents(self) -> list[dict[str, Any]]:
        """Return all currently indexed PDF documents."""
        collection = self._get_collection()
        if collection.count() == 0:
            return []
        registry = self._read_docs_registry()
        if registry:
            return list(registry.values())
        return [
            {
                "doc_id": "persisted",
                "filename": "Persisted PDF Document",
                "chunks": collection.count(),
            }
        ]

    def get_indexed_document(self) -> dict[str, Any] | None:
        """Return summary metadata for indexed documents, or None if empty."""
        docs = self.list_documents()
        if not docs:
            return None
        if len(docs) == 1:
            return docs[0]
        return {
            "filename": f"{len(docs)} PDFs indexed",
            "total_pages": sum(int(d.get("total_pages", 0)) for d in docs),
            "chunks": sum(int(d.get("chunks", 0)) for d in docs),
            "documents": docs,
        }

    def check_ollama(self, model_name: str | None = None) -> dict[str, Any]:
        """Check whether Ollama is reachable and the configured model is pulled."""
        target_model = model_name or config.OLLAMA_MODEL
        tags_url = f"{config.OLLAMA_BASE_URL.rstrip('/')}/api/tags"
        try:
            with urllib.request.urlopen(tags_url, timeout=3) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            return {
                "connected": False,
                "model_available": False,
                "error": (
                    f"Cannot reach Ollama at {config.OLLAMA_BASE_URL}. "
                    "Please make sure the Ollama service is running."
                ),
                "detail": str(exc),
            }

        models = [m.get("name", "") for m in payload.get("models", [])]
        model_available = any(
            name == target_model or name.startswith(f"{target_model}:")
            for name in models
        )
        return {
            "connected": True,
            "model_available": model_available,
            "available_models": models,
            "error": None
            if model_available
            else (
                f"Model '{target_model}' is not installed in Ollama. "
                f"Run: ollama pull {target_model}"
            ),
        }

    def check_health(self) -> dict[str, Any]:
        """Return full health and configuration status for the backend."""
        provider_status = self.provider_manager.get_public_status()
        ollama_model = provider_status.get("ollama_model") or config.OLLAMA_MODEL
        ollama_status = self.check_ollama(ollama_model)
        docs = self.list_documents()
        indexed_doc = self.get_indexed_document()

        if provider_status["mode"] == "api" and provider_status["api"]["has_key"]:
            active_model = provider_status["api"]["model"]
            active_runtime = provider_status["api"]["provider_name"]
        else:
            active_model = ollama_model
            active_runtime = "Ollama"

        return {
            "status": "ok",
            "ollama": ollama_status,
            "provider": provider_status,
            "config": {
                "mode": provider_status["mode"],
                "model": active_model,
                "runtime": active_runtime,
                "embedding_model": config.EMBEDDING_MODEL_NAME,
                "vector_db": "ChromaDB (Persistent)",
                "retrieval": "Hybrid (Dense + BM25 + RRF)",
            },
            "indexed_document": indexed_doc,
            "documents": docs,
        }

    def ingest_pdf(
        self,
        file_bytes: bytes,
        filename: str,
        *,
        replace_all: bool = False,
    ) -> dict[str, Any]:
        """Extract text, chunk, embed, and persist PDF vectors in ChromaDB (multi-PDF safe)."""
        ingest_start = time.perf_counter()

        if len(file_bytes) > config.MAX_PDF_SIZE_BYTES:
            raise PDFProcessingError(
                f"File exceeds the {config.MAX_PDF_SIZE_MB} MB size limit."
            )

        pages, total_pages = extract_pdf_pages(file_bytes, filename)

        safe_name = filename.replace("\\", "_").replace("/", "_")
        doc_id = hashlib.sha256(f"{safe_name}:{len(file_bytes)}".encode("utf-8")).hexdigest()[:12]
        upload_path = config.UPLOAD_DIR / f"{doc_id}_{safe_name}"
        upload_path.write_bytes(file_bytes)

        chunk_texts: list[str] = []
        chunk_metadatas: list[dict[str, Any]] = []
        chunk_ids: list[str] = []

        chunk_counter = 0
        for page_item in pages:
            splits = self._text_splitter.split_text(page_item["text"])
            for split_text in splits:
                chunk_texts.append(split_text)
                chunk_metadatas.append(
                    {
                        "doc_id": doc_id,
                        "source": safe_name,
                        "page": page_item["metadata"]["page"],
                        "chunk_index": chunk_counter,
                    }
                )
                chunk_ids.append(f"{doc_id}_chunk_{chunk_counter}")
                chunk_counter += 1

        if not chunk_texts:
            raise PDFProcessingError("No text chunks could be created from this PDF.")

        embedder = self._get_embedder()
        embeddings = embedder.encode(
            chunk_texts,
            normalize_embeddings=True,
            show_progress_bar=False,
        ).tolist()

        if replace_all:
            self.clear_document()

        collection = self._get_collection()
        # Remove previous chunks for this same doc_id before upserting
        try:
            collection.delete(where={"doc_id": doc_id})
        except Exception:
            pass

        collection.add(
            ids=chunk_ids,
            documents=chunk_texts,
            embeddings=embeddings,
            metadatas=chunk_metadatas,
        )

        total_ms = round((time.perf_counter() - ingest_start) * 1000, 1)
        doc_info = {
            "doc_id": doc_id,
            "filename": safe_name,
            "size_bytes": len(file_bytes),
            "total_pages": total_pages,
            "extracted_pages": len(pages),
            "chunks": len(chunk_texts),
            "processing_ms": total_ms,
            "processing_sec": round(total_ms / 1000, 2),
            "uploaded_at": datetime.now(timezone.utc).isoformat(),
        }
        registry = self._read_docs_registry()
        registry[doc_id] = doc_info
        self._write_docs_registry(registry)
        return doc_info

    def delete_document(self, doc_id: str) -> bool:
        """Delete a single indexed PDF from ChromaDB and the document registry."""
        registry = self._read_docs_registry()
        if doc_id not in registry:
            return False
        collection = self._get_collection()
        try:
            collection.delete(where={"doc_id": doc_id})
        except Exception:
            pass
        del registry[doc_id]
        self._write_docs_registry(registry)
        return True

    def clear_document(self) -> None:
        """Clear all stored vectors from ChromaDB and reset active document state."""
        try:
            self._chroma_client.delete_collection(name=config.CHROMA_COLLECTION_NAME)
        except Exception:
            pass
        self._get_collection()
        self._write_docs_registry({})

    def _normalize_history(
        self, history: list[dict[str, str]] | None
    ) -> list[dict[str, str]]:
        if not history:
            return []
        cleaned: list[dict[str, str]] = []
        for item in history[-config.MAX_HISTORY_TURNS :]:
            role = str(item.get("role", "")).strip().lower()
            content = str(item.get("content", "")).strip()
            if role in ("user", "assistant") and content:
                cleaned.append({"role": role, "content": content})
        return cleaned

    def rewrite_query_with_history(
        self,
        question: str,
        history: list[dict[str, str]],
        mode: str,
        active_model: str,
        platform_spec: Any,
        api_key: str | None,
    ) -> str:
        """Rewrite a follow-up question into a standalone search query using recent history."""
        if not history:
            return question

        recent_text = "\n".join(
            f"{m['role'].capitalize()}: {m['content'][:300]}" for m in history[-4:]
        )
        rewrite_system = (
            "Rewrite the user's latest follow-up question into a self-contained search query "
            "using the conversation history. Output ONLY the rewritten query, nothing else."
        )
        rewrite_user = f"Conversation:\n{recent_text}\n\nLatest question: {question}"

        try:
            if mode == "api" and platform_spec is not None and api_key is not None:
                rewritten, _ = invoke_platform_chat(
                    platform_spec,
                    api_key,
                    active_model,
                    rewrite_system,
                    rewrite_user,
                    temperature=0.0,
                )
            else:
                llm = ChatOllama(
                    model=active_model,
                    base_url=config.OLLAMA_BASE_URL,
                    temperature=0.0,
                    num_ctx=config.OLLAMA_NUM_CTX,
                )
                resp = llm.invoke(
                    [
                        SystemMessage(content=rewrite_system),
                        HumanMessage(content=rewrite_user),
                    ]
                )
                rewritten = str(resp.content).strip()
            if rewritten and len(rewritten) < 400:
                return rewritten
        except Exception:
            pass
        return question

    def retrieve_chunks(
        self,
        query: str,
        doc_ids: list[str] | None = None,
        top_k: int = config.TOP_K,
    ) -> tuple[list[RetrievedChunk], float]:
        """Embed query and run hybrid retrieval + reranking."""
        collection = self._get_collection()
        doc_count = collection.count()
        if doc_count == 0:
            raise NoDocumentIndexedError(
                "No PDF document is indexed yet. Please upload a PDF first."
            )

        retrieval_start = time.perf_counter()
        embedder = self._get_embedder()
        query_embedding = embedder.encode(
            [query],
            normalize_embeddings=True,
            show_progress_bar=False,
        ).tolist()

        chunks = self.retriever.retrieve(
            collection,
            query_embedding,
            query,
            top_k=top_k,
            doc_ids=doc_ids,
        )
        retrieval_ms = round((time.perf_counter() - retrieval_start) * 1000, 1)
        return chunks, retrieval_ms

    def format_context_and_sources(
        self, chunks: list[RetrievedChunk]
    ) -> tuple[str, list[dict[str, Any]]]:
        """Build LLM context block and deduplicated sorted source citations."""
        context_blocks: list[str] = []
        sources: list[dict[str, Any]] = []
        seen_pages: set[tuple[str, int]] = set()

        for chunk in chunks:
            source_name = str(chunk.metadata.get("source", "document.pdf"))
            page_num = int(chunk.metadata.get("page", 0))
            context_blocks.append(f"[Source: {source_name} | Page {page_num}]\n{chunk.text}")

            if (source_name, page_num) not in seen_pages:
                seen_pages.add((source_name, page_num))
                snippet = chunk.text[:220].strip() + ("..." if len(chunk.text) > 220 else "")
                sources.append(
                    {
                        "source": source_name,
                        "page": page_num,
                        "snippet": snippet,
                        "rerank_score": chunk.rerank_score,
                        "vector_score": chunk.vector_score,
                        "bm25_score": chunk.bm25_score,
                    }
                )

        sources.sort(key=lambda item: (item["source"], item["page"]))
        return "\n\n---\n\n".join(context_blocks), sources

    def _build_llm_messages(
        self,
        question: str,
        context_text: str,
        history: list[dict[str, str]],
    ) -> tuple[list[Any], str]:
        user_prompt = (
            f"Context from uploaded PDF(s):\n\n{context_text}\n\n"
            f"Question: {question}\n\n"
            "Answer based strictly on the context above:"
        )
        messages: list[Any] = [SystemMessage(content=config.RAG_SYSTEM_PROMPT)]
        for msg in history[-4:]:
            if msg["role"] == "user":
                messages.append(HumanMessage(content=msg["content"]))
            else:
                messages.append(AIMessage(content=msg["content"]))
        messages.append(HumanMessage(content=user_prompt))
        return messages, user_prompt

    def ask(
        self,
        question: str,
        *,
        history: list[dict[str, str]] | None = None,
        doc_ids: list[str] | None = None,
    ) -> dict[str, Any]:
        """Run the full RAG pipeline (memory rewrite -> hybrid retrieve -> rerank -> generate)."""
        from rag_graph import run_rag_graph

        return run_rag_graph(
            self,
            question=question,
            history=self._normalize_history(history),
            doc_ids=doc_ids,
        )

    def ask_stream(
        self,
        question: str,
        *,
        history: list[dict[str, str]] | None = None,
        doc_ids: list[str] | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Stream RAG stages, sources, tokens, and final metrics as structured events."""
        cleaned_question = question.strip()
        if not cleaned_question:
            raise RAGServiceError("Please enter a non-empty question.")

        collection = self._get_collection()
        if collection.count() == 0:
            raise NoDocumentIndexedError(
                "No PDF document is indexed yet. Please upload a PDF first."
            )

        mode, active_model, platform_spec, api_key = self.provider_manager.get_active_credentials()
        if mode == "ollama":
            ollama_status = self.check_ollama(active_model)
            if not ollama_status["connected"] or not ollama_status["model_available"]:
                raise OllamaUnavailableError(ollama_status["error"])

        norm_history = self._normalize_history(history)
        total_start = time.perf_counter()

        search_query = cleaned_question
        if norm_history:
            yield {"type": "status", "stage": "rewriting"}
            search_query = self.rewrite_query_with_history(
                cleaned_question, norm_history, mode, active_model, platform_spec, api_key
            )

        yield {"type": "status", "stage": "retrieving"}
        chunks, retrieval_ms = self.retrieve_chunks(search_query, doc_ids=doc_ids)

        if not chunks:
            total_ms = round((time.perf_counter() - total_start) * 1000, 1)
            fallback = "I could not find the answer to this question in the uploaded document."
            yield {"type": "sources", "sources": [], "rewritten_query": search_query}
            yield {"type": "token", "content": fallback}
            yield {
                "type": "done",
                "metrics": {
                    "total_ms": total_ms,
                    "total_sec": round(total_ms / 1000, 2),
                    "retrieval_ms": retrieval_ms,
                    "llm_ms": 0.0,
                    "chunks_retrieved": 0,
                    "tokens": None,
                    "tokens_per_sec": None,
                },
            }
            return

        context_text, sources = self.format_context_and_sources(chunks)
        yield {"type": "sources", "sources": sources, "rewritten_query": search_query}
        yield {"type": "status", "stage": "generating"}

        messages, user_prompt = self._build_llm_messages(
            cleaned_question, context_text, norm_history
        )
        llm_start = time.perf_counter()
        eval_count: int | None = None
        tokens_per_sec: float | None = None

        if mode == "api" and platform_spec is not None and api_key is not None:
            try:
                answer_text, eval_count = invoke_platform_chat(
                    platform_spec,
                    api_key,
                    active_model,
                    config.RAG_SYSTEM_PROMPT,
                    user_prompt,
                    temperature=config.LLM_TEMPERATURE,
                )
            except ProviderError as exc:
                raise RAGServiceError(str(exc)) from exc
            # Stream words smoothly for API providers without SSE proxy overhead
            words = answer_text.split(" ")
            for i, word in enumerate(words):
                yield {"type": "token", "content": word + (" " if i < len(words) - 1 else "")}
            llm_ms = round((time.perf_counter() - llm_start) * 1000, 1)
            if isinstance(eval_count, int) and llm_ms > 0:
                tokens_per_sec = round(eval_count / (llm_ms / 1000.0), 1)
        else:
            llm = ChatOllama(
                model=active_model,
                base_url=config.OLLAMA_BASE_URL,
                temperature=config.LLM_TEMPERATURE,
                num_ctx=config.OLLAMA_NUM_CTX,
            )
            token_count = 0
            try:
                for chunk_msg in llm.stream(messages):
                    piece = str(getattr(chunk_msg, "content", "") or "")
                    if piece:
                        token_count += 1
                        yield {"type": "token", "content": piece}
            except Exception as exc:
                raise OllamaUnavailableError(
                    f"Failed to stream answer with Ollama ({active_model}): {exc}"
                ) from exc
            llm_ms = round((time.perf_counter() - llm_start) * 1000, 1)
            eval_count = token_count or None
            if eval_count and llm_ms > 0:
                tokens_per_sec = round(eval_count / (llm_ms / 1000.0), 1)

        total_ms = round((time.perf_counter() - total_start) * 1000, 1)
        yield {
            "type": "done",
            "metrics": {
                "total_ms": total_ms,
                "total_sec": round(total_ms / 1000, 2),
                "retrieval_ms": retrieval_ms,
                "llm_ms": llm_ms,
                "chunks_retrieved": len(chunks),
                "tokens": eval_count,
                "tokens_per_sec": tokens_per_sec,
            },
        }
