"""Phase 7 ka exit test: python test_pinecone.py"""
from rag.embeddings import embed_query
from rag.vector_store import delete_document, search, store_chunks

DOC_ID = "test-doc"
chunks = [
    {"id": f"{DOC_ID}-p1-c0", "doc_id": DOC_ID, "page": 1,
     "text": "The library opens at 9 am and closes at 5 pm."},
    {"id": f"{DOC_ID}-p2-c0", "doc_id": DOC_ID, "page": 2,
     "text": "Bananas are rich in potassium."},
]

try:
    index = store_chunks(chunks)
    for match in search(index, embed_query("When does the library open?"), DOC_ID):
        print(f"Page {match['page']} | score {match['score']:.3f} | {match['text']}")
    delete_document(index, DOC_ID)
    print("Test data delete ho gaya.")
except Exception as error:
    raise SystemExit(f"ERROR: {type(error).__name__}: {error}")
