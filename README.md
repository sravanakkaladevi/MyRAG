# AI-Powered Multi-PDF RAG Chatbot

A **privacy-first Retrieval-Augmented Generation (RAG) chatbot** built with **FastAPI**, **LangGraph**, **LangChain**, **ChromaDB**, **Sentence Transformers**, and a dark glassmorphism **HTML5 / CSS3 / Vanilla JavaScript** UI.

Upload one or multiple PDFs and ask follow-up questions with **live SSE token streaming**, **hybrid search (Dense Vector + BM25 + RRF)**, **reranking**, and **verifiable page-level source citations** — powered by either **100% local Ollama** or a **locally encrypted API key** across 10+ AI providers.

---

## Key Features

- **Multi-PDF Knowledge Base**: Upload single or multiple PDFs (`POST /api/upload`, `POST /api/upload-multiple`), list indexed documents (`GET /api/documents`), and delete individual PDFs (`DELETE /api/documents/{doc_id}`) without wiping the rest of the index.
- **Hybrid Search + Reranking**: Combines **ChromaDB** dense vector similarity with a zero-dependency **BM25** lexical scorer using **Reciprocal Rank Fusion (RRF)**, followed by reranking (optional `CrossEncoder` or RRF + lexical coverage).
- **Stateful LangGraph Workflow + Conversation Memory**: Orchestrated via **LangGraph** (`StateGraph`: query rewriting from chat history → hybrid retrieval → conditional routing → grounded answer generation or no-context fallback).
- **Async FastAPI + Live SSE Streaming**: Non-blocking FastAPI endpoints with `POST /api/chat/stream` streaming status stages, retrieved source citations, progressive answer tokens, and latency/token metrics.
- **Dual Inference Mode & Local Key Encryption**:
  1. **Local Ollama** (`llama3.2:3b` or any pulled model at `http://localhost:11434`).
  2. **API Key Auto-Detect** across 10+ providers (OpenAI, Anthropic, Google Gemini, Groq, OpenRouter, Hugging Face, xAI, Perplexity, Cerebras, NVIDIA NIM, Together AI, DeepSeek), encrypted locally via Windows DPAPI / local obfuscation (`rag-chatbot/data/provider_config.json`, gitignored).
- **RAG Evaluation & Automated Tests**: Includes [evaluator.py](rag-chatbot/backend/evaluator.py) for measuring **Recall@K**, **MRR**, **Keyword Hit Rate**, **Answer Groundedness**, and **Latency**, plus a `pytest` suite covering provider detection, hybrid retrieval, and the LangGraph pipeline.
- **Docker Ready**: One-command containerized deployment with persistent ChromaDB volume via `docker-compose.yml`.

---

## Architecture

```text
User Query + Chat History
        │
        ▼
[1. LangGraph: rewrite_query]  ──(rewrites follow-up using recent turns)
        │
        ▼
[2. Hybrid Retrieval + Rerank]
   ├── ChromaDB Dense Search (all-MiniLM-L6-v2, CPU)
   └── BM25 Lexical Search
        │  └── Reciprocal Rank Fusion (RRF) + Reranking
        ▼
[3. Conditional Route]
   ├── Chunks found ──▶ [Grounded LLM Generation (Ollama / Cloud API)] ──▶ SSE Stream + Citations
   └── No chunks    ──▶ [Safe Fallback ("Not found in uploaded document")]
```

---

## Project Structure

```text
RAG-CHAT-BOT-FROM-SCRATCH/
├── README.md
├── docker-compose.yml
├── .dockerignore
├── .gitignore
└── rag-chatbot/
    ├── Dockerfile
    ├── backend/
    │   ├── config.py                  # Models, chunking, hybrid/RRF & path settings
    │   ├── main.py                    # Async FastAPI REST & SSE streaming API
    │   ├── pdf_processor.py           # PyPDF validation & page-level text extraction
    │   ├── retrieval_service.py       # BM25, Dense+BM25 RRF hybrid search & reranking
    │   ├── rag_graph.py               # LangGraph StateGraph RAG orchestration
    │   ├── rag_service.py             # Multi-PDF indexing, memory, ChromaDB & streaming
    │   ├── provider_service.py        # 10+ provider auto-detection & local key encryption
    │   ├── evaluator.py               # Recall@K, MRR, keyword hit & groundedness metrics
    │   ├── test_provider_service.py   # Provider detection & key encryption tests
    │   ├── test_retrieval_service.py  # BM25, RRF fusion & reranking tests
    │   ├── test_rag_pipeline.py       # LangGraph, memory & evaluator tests
    │   └── requirements.txt
    ├── frontend/
    │   ├── index.html                 # Chat UI, multi-PDF dropzone & Settings modal
    │   ├── style.css                  # Dark glassmorphism theme & responsive layout
    │   ├── script.js                  # Multi-PDF upload, chat history & SSE client
    │   └── package.json               # marked, dompurify, vanilla-tilt
    └── data/                          # Local uploads, ChromaDB & encrypted config (gitignored)
```

---

## Quick Start

### Option A: Run Locally

1. **Install Frontend & Backend Dependencies**
   ```cmd
   cd rag-chatbot\frontend
   npm install

   cd ..\backend
   pip install -r requirements.txt
   ```

2. **Start Ollama (for 100% local mode)**
   ```cmd
   ollama pull llama3.2:3b
   ```
   *(Or skip Ollama and paste a free NVIDIA NIM / OpenAI / Gemini / Groq API key in **Settings**.)*

3. **Run the Server**
   ```cmd
   cd rag-chatbot\backend
   uvicorn main:app --host 127.0.0.1 --port 8000 --reload
   ```
   Open **http://127.0.0.1:8000**.

### Option B: Run with Docker

```bash
docker compose up --build
```
Open **http://127.0.0.1:8000**. Data persists in `./rag-chatbot/data`.

---

## REST & Streaming API

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Backend, Ollama, active provider, and indexed PDFs status |
| `GET` | `/api/documents` | List all currently indexed PDFs |
| `POST` | `/api/upload` | Upload, chunk, embed, and index a single PDF |
| `POST` | `/api/upload-multiple` | Upload and index multiple PDFs in one request |
| `DELETE` | `/api/documents/{doc_id}` | Delete a single PDF from ChromaDB |
| `DELETE` | `/api/document` | Clear all indexed PDFs from ChromaDB |
| `POST` | `/api/chat` | Ask a question with conversation history & `doc_ids` filter |
| `POST` | `/api/chat/stream` | Stream status, source citations, tokens, and metrics via SSE |
| `GET` | `/api/provider` | Get active mode, masked key info, and recorded models |
| `POST` | `/api/provider/api-key` | Auto-detect platform, record models, and encrypt key locally |
| `POST` | `/api/provider/mode` | Switch between `ollama` and `api` or change active model |
| `POST` | `/api/provider/refresh-models` | Re-fetch models for the saved API key |
| `DELETE` | `/api/provider/api-key` | Delete the stored API key and revert to Ollama |

---

## Running Tests

```cmd
python -m pytest rag-chatbot/backend/ -v
```
