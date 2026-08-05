"""
Ingestion pipeline: load raw documents -> chunk -> fit embedding model on the
corpus -> upsert chunks + embeddings + metadata into a persistent Chroma
vector store.

Run: python3 ingest.py
"""

from pathlib import Path
import shutil

import chromadb

from chunking import chunk_document
from embeddings import LSAEmbeddingFunction

DATA_DIR = Path(__file__).parent / "data"
DB_DIR = Path(__file__).parent / "chroma_db"
COLLECTION_NAME = "enterprise_docs"


def load_documents():
    docs = []
    for path in sorted(DATA_DIR.glob("*.txt")):
        docs.append((path.stem, path.read_text()))
    return docs


def main():
    print(f"Loading documents from {DATA_DIR} ...")
    documents = load_documents()
    print(f"Loaded {len(documents)} documents.")

    all_chunks = []
    for source, text in documents:
        chunks = chunk_document(text, source=source, chunk_size=500, chunk_overlap=80)
        print(f"  {source}: {len(chunks)} chunks")
        all_chunks.extend(chunks)
    print(f"Total chunks: {len(all_chunks)}")

    # Fit the embedding pipeline on the full chunk corpus and persist it so
    # query-time embedding uses the exact same fitted transform.
    embedder = LSAEmbeddingFunction(n_components=64)
    embedder.fit([c.text for c in all_chunks])
    embedder.save()
    print(f"Embedding pipeline fit on {len(all_chunks)} chunks and saved.")

    # Reset the persistent vector store for a clean re-ingest.
    if DB_DIR.exists():
        shutil.rmtree(DB_DIR)
    client = chromadb.PersistentClient(path=str(DB_DIR))
    collection = client.create_collection(
        name=COLLECTION_NAME,
        embedding_function=embedder,
        metadata={"hnsw:space": "cosine"},
    )

    ids = [f"{c.source}::{c.chunk_index}" for c in all_chunks]
    texts = [c.text for c in all_chunks]
    metadatas = [{"source": c.source, "chunk_index": c.chunk_index} for c in all_chunks]

    collection.add(ids=ids, documents=texts, metadatas=metadatas)
    print(f"Upserted {collection.count()} chunks into Chroma collection '{COLLECTION_NAME}' at {DB_DIR}")


if __name__ == "__main__":
    main()
