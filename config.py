from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
CHROMA_DIR = BASE_DIR / "chroma_db"

# ChromaDB collection configuration
CHROMA_COLLECTION_CONFIG = {"hnsw": {"space": "cosine"}}

COLLECTION_NAME = "local_documents"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

OLLAMA_BASE_URL = "http://localhost:11434"
OLLAMA_MODEL = "llama3.2:3b"

CHUNK_SIZE = 70
CHUNK_OVERLAP = 10
TOP_K = 6

# Reranking settings
RERANKING_ENABLED = True
RERANKING_TOP_K = 16
RERANKING_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

