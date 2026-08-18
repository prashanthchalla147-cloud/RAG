from functools import lru_cache
from typing import Any, Dict, List, Optional

import chromadb
from sentence_transformers import CrossEncoder, SentenceTransformer

from config import (
    CHROMA_COLLECTION_CONFIG,
    CHROMA_DIR,
    COLLECTION_NAME,
    EMBEDDING_MODEL,
    RERANKING_ENABLED,
    RERANKING_MODEL,
    RERANKING_TOP_K,
)


@lru_cache(maxsize=1)
def get_embedding_model() -> SentenceTransformer:
    return SentenceTransformer(EMBEDDING_MODEL)


@lru_cache(maxsize=1)
def get_reranker_model() -> CrossEncoder:
    return CrossEncoder(RERANKING_MODEL)


def get_collection():
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        configuration=CHROMA_COLLECTION_CONFIG,
    )


def get_source_list() -> List[str]:
    collection = get_collection()
    if collection.count() == 0:
        return []
    result = collection.get(include=["metadatas"])
    metadatas = result.get("metadatas", []) or []
    sources = sorted({metadata.get("source", "unknown") for metadata in metadatas if metadata})
    return sources


def embed_texts(texts: List[str]) -> List[List[float]]:
    model = get_embedding_model()
    embeddings = model.encode(
        texts,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return embeddings.tolist()


def query_documents(question: str, top_k: int, source_filter: Optional[str] = None) -> List[Dict[str, Any]]:
    collection = get_collection()
    if collection.count() == 0:
        return []

    query_embedding = embed_texts([question])[0]
    initial_n = min(
        RERANKING_TOP_K if RERANKING_ENABLED else top_k,
        collection.count(),
    )
    query_kwargs = {
        "query_embeddings": [query_embedding],
        "n_results": initial_n,
        "include": ["documents", "metadatas", "distances"],
    }
    if source_filter:
        query_kwargs["where"] = {"source": source_filter}

    result = collection.query(**query_kwargs)

    documents = result.get("documents", [[]])[0]
    metadatas = result.get("metadatas", [[]])[0]
    distances = result.get("distances", [[]])[0]

    if RERANKING_ENABLED and documents:
        reranker = get_reranker_model()
        scores = reranker.predict([(question, doc) for doc in documents])
        ranked_indices = sorted(range(len(documents)), key=lambda i: scores[i], reverse=True)
        ranked_indices = ranked_indices[:top_k]
    else:
        ranked_indices = list(range(min(top_k, len(documents))))

    matches = []
    for idx in ranked_indices:
        matches.append(
            {
                "text": documents[idx],
                "metadata": metadatas[idx] or {},
                "distance": float(distances[idx]),
            }
        )
    return matches
