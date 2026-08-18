import hashlib
from pathlib import Path

from chunking import chunk_text
from config import CHUNK_OVERLAP, CHUNK_SIZE, DATA_DIR
from document_loader import discover_documents, load_document
from vector_store import embed_texts, get_collection


def stable_id(path: Path, chunk_number: int, content: str) -> str:
    payload = f"{path.resolve()}::{chunk_number}::{content}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def ingest(reset: bool = True) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    collection = get_collection()

    if reset:
        existing = collection.get(include=[])
        existing_ids = existing.get("ids", [])
        if existing_ids:
            collection.delete(ids=existing_ids)

    total_chunks = 0

    for path in discover_documents(DATA_DIR):
        print(f"Reading: {path.name}")
        text = load_document(path)
        chunks = chunk_text(text, CHUNK_SIZE, CHUNK_OVERLAP)

        if not chunks:
            print(f"  Skipped: no readable text")
            continue

        ids = [stable_id(path, i, chunk) for i, chunk in enumerate(chunks)]
        metadatas = [
            {
                "source": path.name,
                "path": str(path),
                "chunk": i,
            }
            for i in range(len(chunks))
        ]
        embeddings = embed_texts(chunks)

        collection.upsert(
            ids=ids,
            documents=chunks,
            metadatas=metadatas,
            embeddings=embeddings,
        )
        total_chunks += len(chunks)
        print(f"  Stored {len(chunks)} chunks")

    print(f"\nIngestion complete. Total chunks: {total_chunks}")


if __name__ == "__main__":
    ingest(reset=True)
