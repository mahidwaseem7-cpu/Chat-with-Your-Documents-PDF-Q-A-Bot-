"""Pinecone storage (Phase 7). Har document ka alag namespace (doc_id)."""
import os
import time

from pinecone import Pinecone, ServerlessSpec

from rag.embeddings import embed_documents
from utils.config import EMBEDDING_DIMENSIONS, require

BATCH_SIZE = 100


def get_index():
    """Index return karta hai; na ho to bana deta hai."""
    name = os.getenv("PINECONE_INDEX_NAME", "").strip() or "ai-document-assistant"
    pc = Pinecone(api_key=require("PINECONE_API_KEY"))
    if not pc.has_index(name):
        pc.create_index(
            name=name,
            dimension=EMBEDDING_DIMENSIONS,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )
    dimension = pc.describe_index(name).dimension
    if dimension != EMBEDDING_DIMENSIONS:
        raise ValueError(
            f"Index '{name}' ki dimension {dimension} hai, {EMBEDDING_DIMENSIONS} chahiye."
        )
    return pc.Index(name)


def vector_count(index, doc_id: str) -> int:
    namespace = index.describe_index_stats().namespaces.get(doc_id)
    return namespace.vector_count if namespace else 0


def store_chunks(chunks: list[dict], timeout: int = 60):
    """Chunks upsert karta hai aur search ke liye nazar aane tak rukta hai."""
    index = get_index()
    doc_id = chunks[0]["doc_id"]
    # Same PDF pehle se mojood ho to dobara embed na karein (quota bachta hai)
    if vector_count(index, doc_id) == len(chunks):
        return index

    values = embed_documents([chunk["text"] for chunk in chunks])
    vectors = [
        {
            "id": chunk["id"],
            "values": value,
            "metadata": {"doc_id": doc_id, "page": chunk["page"], "text": chunk["text"]},
        }
        for chunk, value in zip(chunks, values)
    ]
    for start in range(0, len(vectors), BATCH_SIZE):
        index.upsert(vectors=vectors[start:start + BATCH_SIZE], namespace=doc_id)

    deadline = time.time() + timeout
    while vector_count(index, doc_id) < len(chunks):
        if time.time() > deadline:
            raise ValueError("Pinecone mein records abhi tak nazar nahi aaye.")
        time.sleep(2)
    return index


def search(index, vector: list[float], doc_id: str, top_k: int = 4) -> list[dict]:
    result = index.query(
        vector=vector, top_k=top_k, namespace=doc_id, include_metadata=True
    )
    return [
        {
            "page": int(match.metadata["page"]),
            "text": match.metadata["text"],
            "score": match.score,
        }
        for match in result.matches
    ]


def delete_document(index, doc_id: str, timeout: int = 60) -> None:
    """Document ke vectors delete karta hai aur stats update hone tak rukta hai."""
    if not vector_count(index, doc_id):
        return
    index.delete(delete_all=True, namespace=doc_id)
    deadline = time.time() + timeout
    while vector_count(index, doc_id):
        if time.time() > deadline:
            raise ValueError("Pinecone se delete confirm nahi hua.")
        time.sleep(2)
