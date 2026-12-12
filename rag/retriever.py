"""Sawal ke liye relevant chunks nikalna (Phase 8)."""
from rag.embeddings import embed_query
from rag.vector_store import search

TOP_K = 4
MIN_SCORE = 0.5  # shuruati value; apni PDFs ke scores dekh kar tune karein


def retrieve(index, question: str, doc_id: str) -> list[dict]:
    matches = search(index, embed_query(question), doc_id, top_k=TOP_K)
    return [match for match in matches if match["score"] >= MIN_SCORE]
