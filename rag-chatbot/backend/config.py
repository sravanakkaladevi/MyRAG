"""Centralized configuration for the RAG Chatbot backend."""

from pathlib import Path

# Directory paths (resolved relative to rag-chatbot/)
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
UPLOAD_DIR = DATA_DIR / "uploads"
CHROMA_PERSIST_DIR = DATA_DIR / "chroma_db"
INDEX_STATE_FILE = DATA_DIR / "indexed_doc.json"
INDEXED_DOCS_FILE = DATA_DIR / "indexed_docs.json"
PROVIDER_CONFIG_FILE = DATA_DIR / "provider_config.json"
FRONTEND_DIR = BASE_DIR / "frontend"

# Ensure data directories exist
DATA_DIR.mkdir(parents=True, exist_ok=True)
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
CHROMA_PERSIST_DIR.mkdir(parents=True, exist_ok=True)

# Ollama LLM configuration
OLLAMA_BASE_URL = "http://localhost:11434"
OLLAMA_MODEL = "llama3.2:3b"
OLLAMA_NUM_CTX = 4096
LLM_TEMPERATURE = 0.1

# Embedding model configuration (CPU keeps MX-series VRAM free for Ollama)
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DEVICE = "cpu"

# Text chunking & retrieval configuration
CHUNK_SIZE = 800
CHUNK_OVERLAP = 150
TOP_K = 4
HYBRID_CANDIDATES_K = 12
RRF_K = 60
ENABLE_CROSS_ENCODER_RERANKER = False
CROSS_ENCODER_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"
MAX_HISTORY_TURNS = 6

# Upload guardrails
MAX_PDF_SIZE_MB = 50
MAX_PDF_SIZE_BYTES = MAX_PDF_SIZE_MB * 1024 * 1024

# ChromaDB collection name
CHROMA_COLLECTION_NAME = "rag_pdf_documents"

# Grounded system prompt to prevent hallucinations
RAG_SYSTEM_PROMPT = (
    "You are a helpful AI assistant answering questions strictly from the uploaded PDF document.\n"
    "Rules:\n"
    "1. Answer ONLY using the provided context excerpts below.\n"
    "2. Do NOT use outside knowledge or guess facts that are not explicitly stated in the context.\n"
    "3. If the context does not contain enough information to answer the question, respond clearly with:\n"
    "   \"I could not find the answer to this question in the uploaded document.\"\n"
    "4. Keep your answer clear, accurate, and concise."
)
