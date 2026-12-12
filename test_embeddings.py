"""Phase 6 ka exit test: python test_embeddings.py"""
from rag.embeddings import embed_documents, embed_query


def similarity(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    return dot / (sum(x * x for x in a) ** 0.5 * sum(y * y for y in b) ** 0.5)


try:
    related, unrelated = embed_documents([
        "The library opens at 9 am and closes at 5 pm.",
        "Bananas are rich in potassium.",
    ])
    query = embed_query("What time does the library open?")
except ValueError as error:
    raise SystemExit(f"ERROR: {error}")

print("Dimensions:", len(query), len(related))
print("Related score:  ", round(similarity(query, related), 3))
print("Unrelated score:", round(similarity(query, unrelated), 3))
