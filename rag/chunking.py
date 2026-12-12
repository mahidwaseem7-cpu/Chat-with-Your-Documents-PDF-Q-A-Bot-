"""Page text ko chunks mein todna (Phase 5)."""
import hashlib

from langchain_text_splitters import RecursiveCharacterTextSplitter

CHUNK_SIZE = 1000      # characters
CHUNK_OVERLAP = 150


def document_id(data: bytes) -> str:
    """Same file ko hamesha same ID milti hai (duplicate vectors se bachao)."""
    return hashlib.sha256(data).hexdigest()[:16]


def make_chunks(pages: list[dict], doc_id: str) -> list[dict]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
    )
    chunks = []
    # Har page alag split hota hai, taake har chunk ka page number ek hi ho
    for page in pages:
        for index, text in enumerate(splitter.split_text(page["text"])):
            chunks.append({
                "id": f"{doc_id}-p{page['page']}-c{index}",
                "doc_id": doc_id,
                "page": page["page"],
                "text": text,
            })
    return chunks
