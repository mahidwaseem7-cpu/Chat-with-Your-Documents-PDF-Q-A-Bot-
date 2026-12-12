"""Gemini embeddings (Phase 6)."""
from google import genai
from google.genai import errors, types

from utils.config import EMBEDDING_DIMENSIONS, EMBEDDING_MODEL, require

BATCH_SIZE = 50


def _embed(texts: list[str]) -> list[list[float]]:
    client = genai.Client(api_key=require("GOOGLE_API_KEY"))
    vectors = []
    try:
        for start in range(0, len(texts), BATCH_SIZE):
            # Har text alag Content mein, warna sab ka ek hi vector banta hai
            contents = [
                types.Content(parts=[types.Part.from_text(text=text)])
                for text in texts[start:start + BATCH_SIZE]
            ]
            result = client.models.embed_content(
                model=EMBEDDING_MODEL,
                contents=contents,
                config=types.EmbedContentConfig(
                    output_dimensionality=EMBEDDING_DIMENSIONS
                ),
            )
            vectors.extend(item.values for item in result.embeddings)
    except errors.APIError as error:
        if error.code == 429:
            raise ValueError("Gemini quota/rate limit khatam. Thori der baad try karein.")
        raise ValueError(f"Gemini API error {error.code}. API key aur settings check karein.")
    except Exception as error:
        raise ValueError(f"Gemini se connect nahi ho saka: {type(error).__name__}")

    if len(vectors) != len(texts):
        raise ValueError("Embeddings ki tadaad chunks se match nahi karti.")
    return vectors


def embed_documents(texts: list[str]) -> list[list[float]]:
    return _embed([f"title: none | text: {text}" for text in texts])


def embed_query(question: str) -> list[float]:
    return _embed([f"task: question answering | query: {question}"])[0]
