"""FastAPI application entry point for the RAG Chatbot backend."""

import json

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

import config
from pdf_processor import PDFProcessingError
from provider_service import ProviderError
from rag_service import (
    NoDocumentIndexedError,
    OllamaUnavailableError,
    RAGService,
    RAGServiceError,
)

app = FastAPI(
    title="RAG Chatbot API",
    description="Local PDF Question Answering backend using Ollama, Sentence Transformers, and ChromaDB.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

rag_service = RAGService()


class ChatRequest(BaseModel):
    question: str
    history: list[dict[str, str]] = Field(default_factory=list)
    doc_ids: list[str] | None = None


class ApiKeyRequest(BaseModel):
    api_key: str
    provider: str | None = None
    model: str | None = None
    activate: bool = True


class ProviderModeRequest(BaseModel):
    mode: str | None = None
    ollama_model: str | None = None
    api_model: str | None = None


@app.get("/api/health")
def health_check():
    """Return backend, Ollama, provider, and indexed document status."""
    return rag_service.check_health()


@app.get("/api/provider")
def get_provider_status():
    """Return current provider mode, masked API key metadata, and recorded models."""
    return rag_service.provider_manager.get_public_status()


@app.post("/api/provider/api-key")
def save_api_key(request: ApiKeyRequest):
    """Detect platform from API key, auto-record models, and store encrypted key locally."""
    try:
        return rag_service.provider_manager.save_api_key(
            request.api_key,
            provider_override=request.provider,
            model_override=request.model,
            activate=request.activate,
        )
    except ProviderError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/provider/mode")
def update_provider_mode(request: ProviderModeRequest):
    """Switch between local Ollama and stored API key mode, or update active model."""
    try:
        return rag_service.provider_manager.update_selection(
            mode=request.mode,
            ollama_model=request.ollama_model,
            api_model=request.api_model,
        )
    except ProviderError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/provider/refresh-models")
def refresh_provider_models():
    """Re-fetch and record available models using the locally stored API key."""
    try:
        return rag_service.provider_manager.refresh_saved_models()
    except ProviderError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.delete("/api/provider/api-key")
def delete_api_key():
    """Delete the locally stored API key and switch back to Ollama."""
    return rag_service.provider_manager.delete_api_key()


@app.get("/api/documents")
async def list_documents():
    """Return all currently indexed PDF documents."""
    docs = await run_in_threadpool(rag_service.list_documents)
    return {"documents": docs}


@app.post("/api/upload")
async def upload_pdf(file: UploadFile = File(...)):
    """Upload, extract, chunk, embed, and store a PDF in ChromaDB."""
    filename = file.filename or "uploaded.pdf"
    try:
        file_bytes = await file.read()
        doc_info = await run_in_threadpool(rag_service.ingest_pdf, file_bytes, filename)
        return {
            "status": "ready",
            "message": f"Indexed {doc_info['total_pages']} pages ({doc_info['chunks']} chunks).",
            "document": doc_info,
            "documents": rag_service.list_documents(),
        }
    except PDFProcessingError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Unexpected error while processing PDF: {exc}",
        ) from exc


@app.post("/api/upload-multiple")
async def upload_multiple_pdfs(files: list[UploadFile] = File(...)):
    """Upload and index multiple PDFs into ChromaDB in one request."""
    if not files:
        raise HTTPException(status_code=400, detail="No PDF files provided.")

    indexed: list[dict] = []
    errors: list[dict] = []
    for file in files:
        filename = file.filename or "uploaded.pdf"
        try:
            file_bytes = await file.read()
            doc_info = await run_in_threadpool(rag_service.ingest_pdf, file_bytes, filename)
            indexed.append(doc_info)
        except PDFProcessingError as exc:
            errors.append({"filename": filename, "error": str(exc)})
        except Exception as exc:
            errors.append({"filename": filename, "error": str(exc)})

    if not indexed and errors:
        raise HTTPException(status_code=400, detail=errors[0]["error"])

    return {
        "status": "ready",
        "indexed": indexed,
        "errors": errors,
        "documents": rag_service.list_documents(),
    }


@app.delete("/api/documents/{doc_id}")
async def delete_single_document(doc_id: str):
    """Remove a single PDF from ChromaDB by doc_id."""
    removed = await run_in_threadpool(rag_service.delete_document, doc_id)
    if not removed:
        raise HTTPException(status_code=404, detail="Document not found.")
    docs = rag_service.list_documents()
    return {
        "status": "ready" if docs else "no_document",
        "documents": docs,
    }


@app.delete("/api/document")
async def clear_document():
    """Clear all currently indexed PDFs from ChromaDB."""
    await run_in_threadpool(rag_service.clear_document)
    return {"status": "no_document", "message": "Document index cleared.", "documents": []}


@app.post("/api/chat")
async def chat(request: ChatRequest):
    """Answer a question using retrieved PDF chunks, memory, and LangGraph."""
    try:
        return await run_in_threadpool(
            rag_service.ask,
            request.question,
            history=request.history,
            doc_ids=request.doc_ids,
        )
    except NoDocumentIndexedError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except OllamaUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except RAGServiceError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Unexpected error generating response: {exc}",
        ) from exc


@app.post("/api/chat/stream")
async def chat_stream(request: ChatRequest):
    """Stream RAG status, source citations, answer tokens, and metrics via SSE."""

    def event_generator():
        try:
            for event in rag_service.ask_stream(
                request.question,
                history=request.history,
                doc_ids=request.doc_ids,
            ):
                yield f"data: {json.dumps(event)}\n\n"
        except (NoDocumentIndexedError, OllamaUnavailableError, RAGServiceError) as exc:
            yield f"data: {json.dumps({'type': 'error', 'detail': str(exc)})}\n\n"
        except Exception as exc:
            yield f"data: {json.dumps({'type': 'error', 'detail': f'Unexpected error: {exc}'})}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


if config.FRONTEND_DIR.exists():
    app.mount(
        "/",
        StaticFiles(directory=str(config.FRONTEND_DIR), html=True),
        name="frontend",
    )
